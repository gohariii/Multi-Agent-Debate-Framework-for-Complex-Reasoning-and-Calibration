Multi-Agent Debate Framework for Complex Reasoning and Calibration
An empirical evaluation framework designed to investigate whether multi-agent debate improves reasoning quality and confidence calibration (ECE) in high-stakes domain QA without incurring uncalibrated computational costs.

📌 Overview
Standard single-shot LLM responses often suffer from overconfidence and reasoning hallucinations when tackling complex, domain-specific questions. This project introduces a modular multi-agent orchestration pipeline where diverse LLM agents engage in structured multi-round debates. A dedicated judge agent evaluates argument validity and confidence scores to produce a calibrated final decision.

🔑 Key Features
Multi-Agent Orchestration: Structured multi-turn debate using LangGraph / CrewAI.

Heterogeneous Agents Support: Run debates across open-source models (Llama 3, Qwen) via free inference endpoints (Groq API, Google AI Studio).

Calibration First (ECE): Focuses on Expected Calibration Error (ECE) and Reliability Diagrams alongside standard accuracy metrics.

Compute-Matched Benchmarking: Fair comparison framework normalizing API calls and token counts against single-shot and self-consistency baselines.

Extensible & Domain-Agnostic: Built with FastAPI and Python, designed as a proof-of-concept ready for adaptation to complex reasoning benchmarks.
