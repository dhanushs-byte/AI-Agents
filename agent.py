
import os
import json
import asyncio

from dotenv import load_dotenv
from openai import AsyncOpenAI

from main import (
    execute_tool,
    tool_descriptions,
    MAX_ITERATIONS
)

# ==========================================
# 1. ENVIRONMENT CONFIGURATION
# ==========================================

load_dotenv()

API_KEY = os.getenv("OPENROUTER_API_KEY")
MODEL = os.getenv("OPENROUTER_MODEL")

if not API_KEY:
    raise ValueError("OPENROUTER_API_KEY is missing in .env")

if not MODEL:
    raise ValueError("OPENROUTER_MODEL is missing in .env")

client = AsyncOpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=API_KEY
)


# ==========================================
# 2. AGENT CONFIGURATION
# ==========================================

SYSTEM_PROMPT = """
You are a helpful business AI agent.

You can use the available tools to complete user goals.

Rules:
1. Use get_sales to retrieve monthly sales.
2. Use calculate for mathematical calculations.
3. Use search_kb to search company information.
4. Use draft_email only when an email draft is requested.
5. Never invent tool results.
6. After receiving observations, decide whether another
   tool is needed.
7. Return a clear final answer when the task is complete.
8. If the task cannot be completed, explain why.
"""

TOOLS = tool_descriptions()


# ==========================================
# 3. AGENT LOOP
# ==========================================

async def run_agent(goal: str, max_iterations=None):

    limit = (
        MAX_ITERATIONS
        if max_iterations is None
        else max_iterations
    )

    if not isinstance(limit, int) or limit < 1:
        raise ValueError("max_iterations must be a positive integer")

    # Conversation history
    messages = [
        {
            "role": "system",
            "content": SYSTEM_PROMPT
        },
        {
            "role": "user",
            "content": goal
        }
    ]

    print("\n" + "=" * 60)
    print("AI AGENT STARTED")
    print("=" * 60)

    print("Goal:", goal)

    # ======================================
    # AGENT ITERATION
    # ======================================

    for iteration in range(limit):

        step = iteration + 1

        print(f"\nSTEP {step}")
        print("-" * 60)

        try:

            # 1. THOUGHT / DECISION
            print("Thought: The agent is evaluating the goal.")

            response = await client.chat.completions.create(
                model=MODEL,
                messages=messages,
                tools=TOOLS,
                tool_choice="auto",
                temperature=0
            )

            assistant_message = response.choices[0].message

            # Preserve the assistant response
            messages.append(
                assistant_message.model_dump(
                    exclude_none=True
                )
            )

            # ==================================
            # 2. FINAL ANSWER CHECK
            # ==================================

            if not assistant_message.tool_calls:

                final_answer = (
                    assistant_message.content
                    or "The agent returned an empty response."
                )

                print("\nFinal Answer:")
                print(final_answer)

                print("\nAgent completed successfully.")

                return final_answer

            # ==================================
            # 3. ACTION AND OBSERVATION
            # ==================================

            for tool_call in assistant_message.tool_calls:

                tool_name = tool_call.function.name

                print("\nAction:")
                print(f"Tool: {tool_name}")

                try:
                    arguments = json.loads(
                        tool_call.function.arguments
                    )

                    print("Arguments:", arguments)

                    # Execute registered tool
                    result = execute_tool(
                        tool_name,
                        arguments
                    )

                except (ValueError, TypeError, json.JSONDecodeError) as error:

                    result = {
                        "error": str(error)
                    }

                except Exception as error:

                    print("Unrecoverable tool error:", error)

                    return (
                        f"Agent stopped due to unrecoverable "
                        f"tool error: {error}"
                    )

                # Observation
                print("\nObservation:")
                print(json.dumps(result, indent=4))

                # Add tool result to conversation
                messages.append({
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": json.dumps(result)
                })

                # Stop if human approval is required
                if (
                    isinstance(result, dict)
                    and result.get("status") == "approval_required"
                ):
                    print("\nAgent paused for human approval.")
                    return (
                        "Approval required before executing "
                        f"{tool_name}."
                    )

        except Exception as error:

            print("\nAgent error:", str(error))

            return (
                f"Agent stopped due to an unrecoverable "
                f"error: {error}"
            )

    # ======================================
    # 4. ITERATION LIMIT
    # ======================================

    print("\n" + "=" * 60)
    print("MAXIMUM ITERATIONS REACHED")
    print("=" * 60)

    print(f"Iteration limit: {limit}")
    print("Agent stopped to prevent unlimited execution.")

    return "Maximum iterations reached."


# ==========================================
# 5. TEST 1: SUCCESSFUL AGENT TASK
# ==========================================

async def test_successful_task():

    print("\n\nTEST 1: SUCCESSFUL TASK")

    goal = (
        "What were total sales in March, "
        "and what is 12% of that?"
    )

    result = await run_agent(goal)

    print("\nTEST 1 RESULT:")
    print(result)


# ==========================================
# 6. TEST 2: ITERATION LIMIT
# ==========================================

async def test_iteration_limit():

    print("\n\nTEST 2: ITERATION LIMIT")

    goal = (
        "Retrieve March sales, calculate 12% of sales, "
        "search the knowledge base for leave policy, "
        "and then calculate 5% of the original sales. "
        "Use the tools step by step."
    )

    result = await run_agent(
        goal,
        max_iterations=1
    )

    print("\nTEST 2 RESULT:")
    print(result)


# ==========================================
# 7. MAIN
# ==========================================

async def main():

    await test_successful_task()

    await test_iteration_limit()


if __name__ == "__main__":
    asyncio.run(main())
