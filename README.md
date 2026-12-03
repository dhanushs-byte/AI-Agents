# Week 8 – Day 1: AI Agents + Capstone

## Project Overview

This project demonstrates the development of an AI Agent using Python and OpenRouter API.

The project covers agent architecture, tool calling, the ReAct pattern, tool registry, iteration limits, state management, token budgets and JSON persistence.

## Technologies Used

- Python
- OpenRouter API
- OpenAI Python SDK
- AsyncIO
- JSON
- Python AST
- python-dotenv

## Project Structure

```text
Week8_Day1/
│
├── main.py
├── agent.py
├── state_agent.py
├── successful_run.json
├── iteration_limit_run.json
├── README.md
├── requirements.txt
├── .env
└── .gitignore
```

## Task 1: Agent vs Chat App

- Compared chat applications and AI agents.
- Explained business use cases.
- Demonstrated the ReAct pattern.
- Identified the tools required for business automation.
- Explained risks of running agents without limits.

## Task 2: Tool Registry

Implemented four tools:

1. `get_sales(month)`
2. `search_kb(query)`
3. `calculate(expression)`
4. `draft_email(to, subject, body)`

Features:
- Tool registry dictionary.
- JSON tool schemas.
- Safe calculator using AST without eval().
- Unknown tool error handling.
- Missing argument validation.
- Human approval metadata.

## Task 3: The Agent Loop

Implemented `run_agent(goal)` using OpenRouter.

Features:
- LLM tool calling.
- Thought, Action and Observation workflow.
- Tool execution.
- Conversation history.
- Final answer detection.
- Maximum iteration handling.
- Error handling.

## Task 4: State Management

Implemented a state dictionary containing:

- goal
- messages
- steps
- tokens_used
- status

Additional features:
- Token budget.
- JSON state saving.
- JSON state loading.
- Iteration-limit handling.
- Execution summary table.

## Test Results

### Test 1: Successful Agent Run

- March sales: 482000
- 12% calculation: 57840
- Tokens used: 905
- Status: completed

### Test 2: Iteration Limit

- Maximum iterations: 1
- Tokens used: 294
- Status: iteration_limit

### Test 3: Token Budget

- Token budget: 1
- Actual tokens used: 249
- Status: budget_exceeded

### Task 2 Tool Testing

All direct tool tests completed successfully, including calculator, sales retrieval, knowledge-base search, email approval, unknown-tool handling and JSON schema generation.

## How to Run

Install dependencies:

```bash
pip install -r requirements.txt
```

Configure `.env` with your OpenRouter API key and model ID.

Run Task 2:

```bash
python main.py
```

Run Task 3:

```bash
python agent.py
```

Run Task 4:

```bash
python state_agent.py
```

## Conclusion

Successfully implemented an AI Agent with a tool registry, iterative tool execution, stopping conditions, token tracking and persistent state management.

**Week 8 Day 1 – AI Agents + Capstone completed.**