
import os
import json
import asyncio
import time

from pathlib import Path
from dotenv import load_dotenv
from openai import AsyncOpenAI

from main import execute_tool, tool_descriptions, MAX_ITERATIONS


# ==========================================
# 1. CONFIGURATION
# ==========================================

load_dotenv()

API_KEY = os.getenv("OPENROUTER_API_KEY")
MODEL = os.getenv("OPENROUTER_MODEL")

if not API_KEY or not MODEL:
    raise ValueError("Check OPENROUTER_API_KEY and OPENROUTER_MODEL in .env")

client = AsyncOpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=API_KEY
)

TOOLS = tool_descriptions()

BASE_DIR = Path(__file__).resolve().parent

TOKEN_BUDGET = 10000

SYSTEM_PROMPT = """
You are a helpful business AI agent.

Use available tools to complete the user's goal.

Rules:
1. Use get_sales to retrieve monthly sales.
2. Use calculate for arithmetic.
3. Use search_kb for company information.
4. Use draft_email only when requested.
5. Never invent tool results.
6. Use observations from previous tool calls.
7. Return a clear Final Answer when finished.
8. If a task cannot be completed, explain why.
"""


# ==========================================
# 2. CREATE AGENT STATE
# ==========================================

def create_agent_state(goal: str):

    return {
        "goal": goal,
        "messages": [
            {
                "role": "system",
                "content": SYSTEM_PROMPT
            },
            {
                "role": "user",
                "content": goal
            }
        ],
        "steps": [],
        "tokens_used": 0,
        "status": "running"
    }


# ==========================================
# 3. SAVE STATE TO JSON
# ==========================================

def save_state(state: dict, filename: str):

    file_path = BASE_DIR / filename

    with open(file_path, "w", encoding="utf-8") as file:
        json.dump(
            state,
            file,
            indent=4,
            ensure_ascii=False
        )

    print(f"\nState saved successfully: {file_path.name}")


# ==========================================
# 4. LOAD STATE FROM JSON
# ==========================================

def load_state(filename: str):

    file_path = BASE_DIR / filename

    with open(file_path, "r", encoding="utf-8") as file:
        state = json.load(file)

    print(f"\nState loaded successfully: {file_path.name}")

    return state


# ==========================================
# 5. PRINT SUMMARY TABLE
# ==========================================

def print_summary(state: dict):

    print("\n" + "=" * 85)
    print("AGENT EXECUTION SUMMARY")
    print("=" * 85)

    print(
        f"{'Step':<8}"
        f"{'Tool':<25}"
        f"{'Duration (s)':<20}"
        f"{'Tokens':<12}"
    )

    print("-" * 85)

    for step in state["steps"]:

        print(
            f"{step['step']:<8}"
            f"{step['tool']:<25}"
            f"{step['duration_seconds']:<20.4f}"
            f"{step['tokens']:<12}"
        )

    print("-" * 85)

    print(f"Total tokens used: {state['tokens_used']}")
    print(f"Final status: {state['status']}")


# ==========================================
# 6. STATEFUL AGENT LOOP
# ==========================================

async def run_stateful_agent(
    goal: str,
    max_iterations=MAX_ITERATIONS,
    token_budget=TOKEN_BUDGET
):

    state = create_agent_state(goal)

    print("\n" + "=" * 65)
    print("STATEFUL AI AGENT STARTED")
    print("=" * 65)

    print("Goal:", goal)
    print("Maximum iterations:", max_iterations)
    print("Token budget:", token_budget)

    if max_iterations < 1 or token_budget < 1:
        state["status"] = "error"
        state["error"] = "Iteration limit and token budget must be positive."
        return state

    # ======================================
    # AGENT LOOP
    # ======================================

    for iteration in range(max_iterations):

        step_number = iteration + 1

        print(f"\nSTEP {step_number}")
        print("-" * 65)

        if state["tokens_used"] >= token_budget:

            state["status"] = "budget_exceeded"

            print("Token budget exceeded. Agent stopped.")

            break

        try:

            # ==================================
            # LLM CALL
            # ==================================

            print("Thought: Evaluating the current goal.")

            start_time = time.perf_counter()

            response = await client.chat.completions.create(
                model=MODEL,
                messages=state["messages"],
                tools=TOOLS,
                tool_choice="auto",
                temperature=0
            )

            llm_duration = time.perf_counter() - start_time

            assistant_message = response.choices[0].message

            # Get actual usage from provider response
            usage = response.usage

            call_tokens = (
                usage.total_tokens
                if usage and usage.total_tokens is not None
                else 0
            )

            state["tokens_used"] += call_tokens

            print("LLM tokens:", call_tokens)
            print("Total tokens:", state["tokens_used"])

            # ==================================
            # TOKEN BUDGET CHECK
            # ==================================

            if state["tokens_used"] > token_budget:

                state["status"] = "budget_exceeded"

                state["steps"].append({
                    "step": step_number,
                    "tool": "LLM response",
                    "duration_seconds": round(llm_duration, 4),
                    "tokens": call_tokens
                })

                print("\nToken budget exceeded.")
                print("Agent stopped to prevent further API usage.")

                break

            # Save assistant response
            state["messages"].append(
                assistant_message.model_dump(exclude_none=True)
            )

            # ==================================
            # FINAL ANSWER CHECK
            # ==================================

            if not assistant_message.tool_calls:

                final_answer = (
                    assistant_message.content
                    or "Empty final response."
                )

                state["final_answer"] = final_answer
                state["status"] = "completed"

                state["steps"].append({
                    "step": step_number,
                    "tool": "Final Answer",
                    "duration_seconds": round(llm_duration, 4),
                    "tokens": call_tokens
                })

                print("\nFinal Answer:")
                print(final_answer)

                break

            # ==================================
            # TOOL EXECUTION
            # ==================================

            for index, tool_call in enumerate(
                assistant_message.tool_calls
            ):

                tool_name = tool_call.function.name

                print("\nAction:", tool_name)

                tool_start = time.perf_counter()

                try:

                    arguments = json.loads(
                        tool_call.function.arguments
                    )

                    print("Arguments:", arguments)

                    result = execute_tool(
                        tool_name,
                        arguments
                    )

                except Exception as error:

                    result = {
                        "error": str(error)
                    }

                tool_duration = time.perf_counter() - tool_start

                print("\nObservation:")
                print(json.dumps(result, indent=4))

                # Add tool result to conversation
                state["messages"].append({
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": json.dumps(result)
                })

                # Record tool execution
                state["steps"].append({
                    "step": step_number,
                    "tool": tool_name,
                    "duration_seconds": round(tool_duration, 4),
                    # Count LLM call tokens once per response
                    "tokens": call_tokens if index == 0 else 0
                })

                # Handle human approval
                if (
                    isinstance(result, dict)
                    and result.get("status") == "approval_required"
                ):

                    state["status"] = "approval_required"

                    state["final_answer"] = (
                        f"Human approval required for {tool_name}."
                    )

                    print("\nAgent paused for human approval.")

                    break

            if state["status"] == "approval_required":
                break

        except Exception as error:

            state["status"] = "error"
            state["error"] = str(error)

            print("\nAgent error:", error)

            break

    else:

        # ==================================
        # ITERATION LIMIT
        # ==================================

        state["status"] = "iteration_limit"

        print("\nMaximum iterations reached.")

    print("\nAgent final status:", state["status"])

    return state


# ==========================================
# 7. TEST 1: SUCCESSFUL RUN
# ==========================================

async def test_successful_run():

    print("\n\nTEST 1: SUCCESSFUL RUN")

    goal = (
        "What were total sales in March, "
        "and what is 12% of that?"
    )

    state = await run_stateful_agent(
        goal,
        max_iterations=10,
        token_budget=10000
    )

    save_state(state, "successful_run.json")

    print_summary(state)

    print("\nFINAL STATE OF RUN 1:")
    print(json.dumps(state, indent=4))

    # Reload saved state
    loaded_state = load_state("successful_run.json")

    print("\nRELOADED STATE:")
    print("Goal:", loaded_state["goal"])
    print("Status:", loaded_state["status"])
    print("Tokens used:", loaded_state["tokens_used"])

    return state


# ==========================================
# 8. TEST 2: ITERATION LIMIT RUN
# ==========================================

async def test_iteration_limit_run():

    print("\n\nTEST 2: ITERATION LIMIT RUN")

    goal = (
        "Retrieve March sales, calculate 12% of sales, "
        "search the knowledge base for leave policy, "
        "and calculate 5% of the original sales."
    )

    state = await run_stateful_agent(
        goal,
        max_iterations=1,
        token_budget=10000
    )

    save_state(state, "iteration_limit_run.json")

    print_summary(state)

    print("\nFINAL STATE OF RUN 2:")
    print(json.dumps(state, indent=4))

    # Reload saved state
    loaded_state = load_state("iteration_limit_run.json")

    print("\nRELOADED STATE:")
    print("Goal:", loaded_state["goal"])
    print("Status:", loaded_state["status"])
    print("Tokens used:", loaded_state["tokens_used"])

    return state


# ==========================================
# 9. TEST 3: TOKEN BUDGET
# ==========================================

async def test_token_budget():

    print("\n\nTEST 3: TOKEN BUDGET")

    goal = (
        "What were total sales in March, "
        "and what is 12% of that?"
    )

    state = await run_stateful_agent(
        goal,
        max_iterations=10,
        token_budget=1
    )

    print("\nTOKEN BUDGET TEST RESULT:")
    print("Status:", state["status"])
    print("Tokens used:", state["tokens_used"])

    return state


# ==========================================
# 10. MAIN
# ==========================================

async def main():

    await test_successful_run()

    await test_iteration_limit_run()

    await test_token_budget()


if __name__ == "__main__":
    asyncio.run(main())
