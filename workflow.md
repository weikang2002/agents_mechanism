# Workflow Patterns

Common patterns for building LLM systems. The names follow Anthropic's [Building effective agents](https://www.anthropic.com/engineering/building-effective-agents).

- **Workflow**: LLM calls and tools follow steps defined in code.
- **Agent**: the LLM decides its own steps and tool use at runtime.

Start with the simplest option that works, often a single LLM call with good context. Add a pattern only when it measurably improves results, because each one adds latency, cost, and ways to fail.

## Overview

| Pattern | Idea | Who decides the steps | Use when |
|---|---|---|---|
| [Prompt chaining](#1-prompt-chaining) | Each call works on the previous call's output | Code | The task splits into fixed, ordered steps |
| [Routing](#2-routing) | Classify the input, then send it to a specialized handler | Code, after one classification | Inputs fall into distinct categories |
| [Parallelization](#3-parallelization) | Run calls at the same time, then combine the results | Code | Subtasks are independent, or you want several opinions |
| [Orchestrator-workers](#4-orchestrator-workers) | A lead LLM creates subtasks and delegates them | Lead LLM | Subtasks can't be known in advance |
| [Evaluator-optimizer](#5-evaluator-optimizer) | One LLM generates, another critiques, repeat | Code, based on the evaluator's verdict | Quality criteria are clear and revision helps |
| [Autonomous agent](#6-autonomous-agent) | An LLM uses tools in a loop until done | LLM | The problem is open-ended |

## 1. Prompt chaining

Break a task into a fixed sequence of LLM calls. Checks in code ("gates") between steps can stop or correct the chain early.

```mermaid
flowchart LR
    In([Input]) --> A[LLM call 1] --> G{Gate}
    G -->|pass| B[LLM call 2] --> Out([Output])
    G -->|fail| X([Stop or retry])
```

- **Example**: write an outline, check it covers the required topics, then write the document.
- **Watch out for**: early errors carry through to later steps, and latency grows with each step.

## 2. Routing

Classify the input and send it to a prompt, model, or tool set built for that category. Improving one category then doesn't hurt the others.

```mermaid
flowchart LR
    In([Input]) --> R{Router}
    R -->|category A| A[Handler A] --> Out([Output])
    R -->|category B| B[Handler B] --> Out
    R -->|category C| C[Handler C] --> Out
```

- **Example**: send refunds, technical issues, and general questions to different support prompts, or send easy questions to a cheaper model.
- **Watch out for**: a wrong classification sends the input down the wrong path. Include a fallback route for unclear inputs.

## 3. Parallelization

Run several LLM calls at once and combine their results in code. There are two forms:

- **Sectioning**: split the task into different, independent subtasks.
- **Voting**: run the same task several times and compare or merge the answers.

```mermaid
flowchart LR
    In([Input]) --> A[LLM call A] --> M[Aggregator]
    In --> B[LLM call B] --> M
    In --> C[LLM call C] --> M
    M --> Out([Output])
```

- **Example**: sectioning can answer a request in one call while another screens it for safety. Voting can have several reviewers check the same code for vulnerabilities.
- **Watch out for**: total cost rises with every call, and conflicting results need a clear merge rule.

## 4. Orchestrator-workers

A lead LLM breaks the task down, delegates subtasks to worker LLMs, and synthesizes their results. It can look like parallelization, but here the subtasks are chosen at runtime by the LLM instead of being fixed in code.

```mermaid
flowchart LR
    In([Input]) --> O[Orchestrator]
    O --> W1[Worker 1] --> S[Synthesizer]
    O --> W2[Worker 2] --> S
    O --> W3[Worker n] --> S
    S -.->|more work needed| O
    S --> Out([Output])
```

- **Example**: research that spans many sources, or code changes across an unknown set of files.
- **Watch out for**: workers only know what they are told, so vague instructions lead to gaps or duplicated work. Limit the number of rounds and workers.

## 5. Evaluator-optimizer

One LLM produces an answer and another evaluates it against criteria. The feedback goes back to the generator until the answer passes or a limit is reached.

```mermaid
flowchart LR
    In([Input]) --> G[Generator] -->|draft| E{Evaluator}
    E -->|feedback| G
    E -->|accepted| Out([Output])
```

- **Example**: literary translation, or code revised until it meets a review checklist.
- **Watch out for**: vague criteria cause endless or pointless revisions. Set a maximum number of iterations, and prefer objective checks such as tests where possible.

## 6. Autonomous agent

This one is an agent rather than a workflow. The LLM picks a tool, observes the result, and decides what to do next until it finishes or reaches a limit.

```mermaid
flowchart LR
    In([Task]) --> L[LLM]
    L -->|tool call| T[Tools / environment]
    T -->|result| L
    L -->|done or limit reached| Out([Output])
```

- **Example**: a coding agent that edits files and runs tests until they pass.
- **Watch out for**: errors compound over many steps and cost is hard to predict. Use stopping limits, sandboxing, and human approval for risky actions.

## Choosing a pattern

1. Is one well-prompted LLM call enough? Use that.
2. Are the steps known in advance?
   - Ordered steps: **prompt chaining**
   - Independent steps: **parallelization**
   - Different steps for each type of input: **routing**
3. Does the LLM need to work out the subtasks? Use **orchestrator-workers**.
4. Does the output improve with feedback against clear criteria? Add an **evaluator-optimizer** loop.
5. Is the path impossible to predict? Use an **autonomous agent** with limits.

## Patterns in this repo

The patterns are building blocks and are often combined. The deep research agent uses several:

| Pattern | Where |
|---|---|
| Prompt chaining | The overall flow of clarify → plan → research → report: `run_deep_research` in `scripts/deep_research_agent.py` |
| Orchestrator-workers | The orchestrator picks research tasks each cycle and delegates them to sub-agents: `run_orchestrator` in `scripts/deep_research_agent.py` |
| Parallel execution | Sub-agents from the same cycle run concurrently: `run_research_agents` in `scripts/research_agent.py` |
| Autonomous agent | Each sub-agent loops over `web_search` and `open_url` with cycle and time limits: `ResearchAgent` in `scripts/research_agent.py` |

It does not use routing or a separate evaluator. The orchestrator does look for gaps between cycles, but no second LLM critiques the final report.
