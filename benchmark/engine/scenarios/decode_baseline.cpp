// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "scenarios/decode_baseline.h"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <memory>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "ort_genai.h"
#include "scenarios/utils.h"

namespace engine_benchmark {
namespace {

constexpr int kRandomSeed = 42;

struct RequestRunState {
  std::vector<int32_t> tokens;
  double first_token_ms{-1.0};
  std::chrono::steady_clock::time_point last_token_time;
  std::vector<double> inter_token_latency_ms;
};

bool IsAllowedConcurrency(int concurrency) {
  return concurrency == 1 || concurrency == 2 || concurrency == 4 || concurrency == 8;
}

const char* FinishReasonName(OgaFinishReason reason) {
  switch (reason) {
    case OgaFinishReason_None:
      return "None";
    case OgaFinishReason_Eos:
      return "Eos";
    case OgaFinishReason_StopString:
      return "StopString";
    case OgaFinishReason_MaxGeneratedTokens:
      return "MaxGeneratedTokens";
    case OgaFinishReason_MaxSessionTokens:
      return "MaxSessionTokens";
    case OgaFinishReason_Cancelled:
      return "Cancelled";
    case OgaFinishReason_Failed:
      return "Failed";
    default:
      return "Unknown";
  }
}

}  // namespace

// Self-registers with ScenarioBase::Create so the dispatcher picks this up automatically.
static const ScenarioBase::Registrar<DecodeBaselineScenario> kRegistrar("decode_baseline");

void DecodeBaselineScenario::ValidateConfig(const ScenarioConfig& config) const {
  ScenarioBase::ValidateConfig(config);

  if (!config.prompt_length_k && config.prompt_file.empty()) {
    throw std::invalid_argument("decode_baseline requires prompt_length_k or prompt_file");
  }
  if (!IsAllowedConcurrency(config.concurrency)) {
    throw std::invalid_argument("decode_baseline requires concurrency in [1,2,4,8]");
  }
  if (config.warmup_runs + config.measured_runs < 1) {
    throw std::invalid_argument("decode_baseline requires at least one warmup or measured run");
  }
}

ScenarioExecutionOutput DecodeBaselineScenario::Execute(const ScenarioConfig& config, const BenchmarkContext&) const {
  const std::string log_tag = Name();
  const std::string tag = "[" + log_tag + "] ";
  const bool use_prompt_file = !config.prompt_file.empty();
  // ENGINE_BENCH_PROGRESS: 1 = periodic progress line, 2 = additionally one line per engine step.
  const char* progress_env = std::getenv("ENGINE_BENCH_PROGRESS");
  const int progress_level = progress_env != nullptr ? std::atoi(progress_env) : 0;
  const bool progress_logging = progress_level >= 1;
  // ENGINE_BENCH_PRINT_TOKENS=1 prints the generated token ids of each turn.
  const char* print_tokens_env = std::getenv("ENGINE_BENCH_PRINT_TOKENS");
  const bool print_tokens = print_tokens_env != nullptr && print_tokens_env[0] == '1';
  // ENGINE_BENCH_VARY_PROMPT=1 perturbs every 32nd token of request i's prompt (i > 0) so
  // concurrent requests carry different state.
  const char* vary_prompt_env = std::getenv("ENGINE_BENCH_VARY_PROMPT");
  const bool vary_prompt = vary_prompt_env != nullptr && vary_prompt_env[0] == '1';

  std::cout << tag << "Execute start: model_path='" << config.model_path
            << "', provider='" << config.execution_provider
            << "', concurrency=" << config.concurrency
            << ", measured_runs=" << config.measured_runs;
  if (use_prompt_file) {
    std::cout << ", prompt_file='" << config.prompt_file << "'";
  } else {
    std::cout << ", prompt_length_k=" << config.prompt_length_k.value();
  }
  std::cout << ", generation_tokens=" << config.generation_tokens << std::endl;

  MemorySampler memory;
  memory.Start();
  auto engineResources = CreateEngineResources(config);

  std::unique_ptr<OgaSequences> prompt_tokens;
  if (use_prompt_file) {
    std::ifstream prompt_stream(config.prompt_file, std::ios::binary);
    if (!prompt_stream) {
      throw std::runtime_error("Unable to open prompt_file: " + config.prompt_file);
    }
    std::ostringstream prompt_text;
    prompt_text << prompt_stream.rdbuf();
    prompt_tokens = OgaSequences::Create();
    engineResources.tokenizer->Encode(prompt_text.str().c_str(), *prompt_tokens);
  } else {
    std::mt19937 prompt_random(kRandomSeed);
    prompt_tokens = BuildRulerPromptTokens(config.prompt_length_k.value(), *engineResources.tokenizer, prompt_random);
  }

  const size_t prompt_token_count = prompt_tokens->SequenceCount(0);
  std::cout << tag << "Prompt token count: " << prompt_token_count << std::endl;

  ScenarioExecutionOutput output;
  std::vector<double> ttft_values;
  // Inter-token gaps from measured runs only; warmup samples are never added here.
  std::vector<double> inter_token_latency_values;
  nlohmann::json e2e_ms_values = nlohmann::json::array();
  nlohmann::json tokens_per_s_values = nlohmann::json::array();

  const int total_runs = config.warmup_runs + config.measured_runs;
  int measured_run_index = 0;

  for (int run = 0; run < total_runs; ++run) {
    const bool is_warmup = run < config.warmup_runs;

    std::vector<std::unique_ptr<OgaRequestOptions>> request_options;
    std::vector<std::unique_ptr<OgaTurnOptions>> turn_options;
    std::vector<RequestRunState> request_states(static_cast<size_t>(config.concurrency));
    std::vector<std::unique_ptr<OgaRequest>> requests;
    std::unordered_map<const OgaRequest*, RequestRunState*>
        request_states_by_request;

    request_options.reserve(static_cast<size_t>(config.concurrency));
    turn_options.reserve(static_cast<size_t>(config.concurrency));
    requests.reserve(static_cast<size_t>(config.concurrency));

    // Start timing before submission so TTFT captures arrival-to-first-token, including admission.
    const auto run_start = std::chrono::steady_clock::now();
    size_t generated_tokens = 0;

    for (int i = 0; i < config.concurrency; ++i) {
      request_options.emplace_back(OgaRequestOptions::Create());
      const size_t max_session_tokens =
          prompt_token_count + static_cast<size_t>(config.generation_tokens);
      request_options.back()->SetMaxSessionTokens(max_session_tokens);

      auto& request_state = request_states[static_cast<size_t>(i)];
      request_state.tokens.assign(
          prompt_tokens->SequenceData(0), prompt_tokens->SequenceData(0) + prompt_token_count);
      if (vary_prompt && i > 0) {
        for (size_t pos = 16; pos < prompt_token_count; pos += 32) {
          request_state.tokens[pos] += static_cast<int32_t>(97 * i);
        }
      }

      requests.emplace_back(
          engineResources.engine->CreateRequest(request_options.back().get()));
      request_states_by_request.emplace(
          requests.back().get(), &request_state);
      turn_options.push_back(requests.back()->CreateTurnOptions());
      if (engineResources.uses_dynamic_batching) {
        turn_options.back()->SetSeed(kRandomSeed);
      }
      if (config.force_generation_tokens) {
        turn_options.back()->SetMinGeneratedTokens(static_cast<uint64_t>(config.generation_tokens));
      }
      requests.back()->BeginTurn(
          request_state.tokens.data(), prompt_token_count,
          turn_options.back().get());
    }

    auto event_buffer = engineResources.engine->CreateEventBuffer(
        static_cast<size_t>(config.concurrency));
    size_t consecutive_retries = 0;
    size_t engine_steps = 0;
    auto last_progress = run_start;
    auto step_start = run_start;
    while (engineResources.engine->HasPendingRequests()) {
      step_start = std::chrono::steady_clock::now();
      const size_t event_count = engineResources.engine->Run(
          *event_buffer);
      const auto now = std::chrono::steady_clock::now();
      ++engine_steps;
      if (progress_level >= 2) {
        std::cout << tag << "step " << engine_steps << ": dt_ms="
                  << std::chrono::duration<double, std::milli>(now - step_start).count()
                  << ", events=" << event_count << ", generated_tokens=" << generated_tokens
                  << ", elapsed_s=" << std::chrono::duration<double>(now - run_start).count() << std::endl;
      }
      if (progress_logging && now - last_progress >= std::chrono::seconds(30)) {
        last_progress = now;
        std::cout << tag << "progress: engine_steps=" << engine_steps << ", generated_tokens=" << generated_tokens
                  << ", elapsed_s=" << std::chrono::duration<double>(now - run_start).count() << std::endl;
      }
      for (size_t event_index = 0; event_index < event_count; ++event_index) {
        const auto& event = *event_buffer->Get(event_index);
        if (!RequireRequestEvent(
                event, Name(), consecutive_retries)) {
          continue;
        }
        if ((event.Flags() & OgaEngineEventFlag_Failed) != 0) {
          std::string detail = tag + "request failed: error_code=" +
                               std::to_string(static_cast<int>(event.ErrorCode())) +
                               ", finish_reason=" + std::to_string(static_cast<int>(event.FinishReason())) +
                               ", generated_tokens=" + std::to_string(generated_tokens) +
                               ", elapsed_s=" +
                               std::to_string(std::chrono::duration<double>(now - run_start).count());
          // An unhealthy Engine rethrows its fatal error on the next call; surface its message.
          try {
            auto diagnostic_buffer = engineResources.engine->CreateEventBuffer(1);
            engineResources.engine->Run(*diagnostic_buffer);
          } catch (const std::exception& error) {
            detail += "; engine error: " + std::string(error.what());
          }
          throw std::runtime_error(detail);
        }
        const auto state_it =
            request_states_by_request.find(&event.Request()->get());
        if (state_it == request_states_by_request.end()) {
          throw std::runtime_error(
              log_tag + ": event request has no benchmark state");
        }
        auto* request_state = state_it->second;

        if ((event.Flags() & OgaEngineEventFlag_Token) != 0) {
          request_state->tokens.push_back(event.Token());
          ++generated_tokens;

          const double elapsed_ms =
              std::chrono::duration<double, std::milli>(
                  now - run_start)
                  .count();
          if (request_state->first_token_ms < 0.0) {
            request_state->first_token_ms = elapsed_ms;
          } else {
            request_state->inter_token_latency_ms.push_back(
                std::chrono::duration<double, std::milli>(
                    now - request_state->last_token_time)
                    .count());
          }

          request_state->last_token_time = now;
        }

        if ((event.Flags() & OgaEngineEventFlag_TurnFinished) != 0) {
          const auto reason = event.FinishReason();
          const size_t produced = request_state->tokens.size() - prompt_token_count;
          const auto& usage = event.Usage();
          std::cout << tag << "turn finished: finish_reason=" << FinishReasonName(reason)
                    << ", generated_tokens=" << produced
                    << ", usage_prompt=" << usage.PromptTokens()
                    << ", usage_generated=" << usage.GeneratedTokens()
                    << ", usage_cached_prompt=" << usage.CachedPromptTokens()
                    << ", elapsed_s=" << std::chrono::duration<double>(now - run_start).count() << std::endl;
          if (print_tokens) {
            std::cout << tag << "generated_token_ids:";
            for (size_t i = prompt_token_count; i < request_state->tokens.size(); ++i)
              std::cout << ' ' << request_state->tokens[i];
            std::cout << std::endl;
          }
          // Stop at the first early finish so a long prefill is not repeated for nothing.
          if (produced < static_cast<size_t>(config.generation_tokens) &&
              reason != OgaFinishReason_MaxGeneratedTokens && reason != OgaFinishReason_MaxSessionTokens) {
            throw std::runtime_error(
                tag + "turn finished early: finish_reason=" + FinishReasonName(reason) +
                ", generated_tokens=" + std::to_string(produced) + " of " +
                std::to_string(config.generation_tokens) + ", prompt_tokens=" + std::to_string(prompt_token_count));
          }
        }
      }
    }
    for (const auto& request : requests) {
      request->Close();
    }

    const auto run_end = std::chrono::steady_clock::now();
    const double run_elapsed_ms = std::chrono::duration<double, std::milli>(run_end - run_start).count();
    const double tokens_per_s = static_cast<double>(generated_tokens) / std::max(0.001, run_elapsed_ms / 1000.0);

    std::cout << tag << (is_warmup ? "Warmup run " : "Run ")
              << (is_warmup ? run + 1 : measured_run_index + 1) << "/"
              << (is_warmup ? config.warmup_runs : config.measured_runs)
              << " complete: generated_tokens=" << generated_tokens
              << ", elapsed_ms=" << run_elapsed_ms
              << ", tokens_per_s=" << tokens_per_s;
    for (int i = 0; i < config.concurrency; ++i) {
      const auto& state = request_states[static_cast<size_t>(i)];
      std::cout << ", ttft_ms=" << std::max(0.0, state.first_token_ms)
                << ", itl_p50_ms=" << Percentile(state.inter_token_latency_ms, 50.0)
                << ", itl_mean_ms=" << Mean(state.inter_token_latency_ms);
    }
    std::cout << std::endl;

    if (is_warmup) {
      continue;
    }

    e2e_ms_values.push_back(run_elapsed_ms);
    tokens_per_s_values.push_back(tokens_per_s);

    for (int i = 0; i < config.concurrency; ++i) {
      auto& request_state = request_states[static_cast<size_t>(i)];
      const double ttft_ms = std::max(0.0, request_state.first_token_ms);
      ttft_values.push_back(ttft_ms);

      // Each request record reports its own median inter-token latency, not the global one.
      auto& request_samples = request_state.inter_token_latency_ms;
      const size_t actual_generated = request_state.tokens.size() - prompt_token_count;
      const bool completed = actual_generated == static_cast<size_t>(config.generation_tokens);
      output.requests.push_back(
          {measured_run_index * config.concurrency + i, ttft_ms, Percentile(request_samples, 50.0), completed});
      output.requests.back().inter_token_latency_mean_ms = Mean(request_samples);

      // Summary ITL percentiles are token-weighted: each inter-token gap contributes one sample.
      inter_token_latency_values.insert(
          inter_token_latency_values.end(), request_samples.begin(), request_samples.end());
    }

    ++measured_run_index;
  }

  memory.Stop();
  output.ttft_p5_ms = Percentile(ttft_values, 5.0);
  output.ttft_p50_ms = Percentile(ttft_values, 50.0);
  output.ttft_p95_ms = Percentile(ttft_values, 95.0);
  output.inter_token_latency_p50_ms = Percentile(inter_token_latency_values, 50.0);
  output.inter_token_latency_p95_ms = Percentile(inter_token_latency_values, 95.0);
  output.inter_token_latency_mean_ms = Mean(inter_token_latency_values);
  output.peak_device_memory_mb = BytesToMb(memory.PeakDeviceBytes());
  output.steady_state_device_memory_mb = BytesToMb(memory.SteadyStateDeviceBytes());

  output.scenario_metrics = {
      {"e2e_ms", std::move(e2e_ms_values)},
      {"tokens_per_s", std::move(tokens_per_s_values)},
      {"prompt_tokens", prompt_token_count},
      {"peak_host_memory_mb", BytesToMb(memory.PeakHostBytes())},
  };

  std::cout << tag << "Execute complete: ttft_p50_ms=" << output.ttft_p50_ms
            << ", ttft_p95_ms=" << output.ttft_p95_ms
            << ", inter_token_latency_p50_ms=" << output.inter_token_latency_p50_ms
            << ", inter_token_latency_mean_ms=" << output.inter_token_latency_mean_ms.value_or(0.0)
            << ", inter_token_latency_p95_ms=" << output.inter_token_latency_p95_ms
            << std::endl;

  return output;
}

}  // namespace engine_benchmark
