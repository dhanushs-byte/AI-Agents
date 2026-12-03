
import ast
import operator
import json
from datetime import datetime

# ==========================================
# 1. STOPPING CONDITIONS
# ==========================================

MAX_ITERATIONS = 15
FINAL_ANSWER_MARKER = "Final Answer"
ERROR_STOP = "error"


# ==========================================
# 2. MOCK DATABASE
# ==========================================

SALES_DATA = {
    "January": 350000,
    "February": 410000,
    "March": 482000,
    "April": 390000,
    "November": 525000
}

KNOWLEDGE_BASE = {
    "leave policy": "Employees receive 12 casual leaves per year.",
    "working hours": "Standard working hours are 9 AM to 6 PM.",
    "salary": "Salary is credited on the last working day of each month."
}


# ==========================================
# 3. TOOL 1: GET SALES
# ==========================================

def get_sales(month: str):
    """Retrieve monthly sales from mock database."""

    if not isinstance(month, str) or not month.strip():
        raise ValueError("month must be a non-empty string")

    for stored_month, amount in SALES_DATA.items():
        if stored_month.lower() == month.strip().lower():
            return {
                "month": stored_month,
                "total_sales": amount
            }

    return {
        "error": f"No sales data found for {month}"
    }


# ==========================================
# 4. TOOL 2: SEARCH KNOWLEDGE BASE
# ==========================================

def search_kb(query: str):
    """Search the mock company knowledge base."""

    if not isinstance(query, str) or not query.strip():
        raise ValueError("query must be a non-empty string")

    query = query.lower()

    for keyword, answer in KNOWLEDGE_BASE.items():
        if keyword in query or query in keyword:
            return {
                "query": query,
                "result": answer
            }

    return {
        "query": query,
        "result": "No matching information found."
    }


# ==========================================
# 5. TOOL 3: SAFE CALCULATOR
# ==========================================

# Supported arithmetic operators
SAFE_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos
}


def safe_evaluate(node):
    """Evaluate only permitted mathematical AST nodes."""

    if isinstance(node, ast.Expression):
        return safe_evaluate(node.body)

    elif isinstance(node, ast.Constant):
        if type(node.value) not in (int, float):
            raise ValueError("Only numeric values are allowed")

        return node.value

    elif isinstance(node, ast.BinOp):
        operation = SAFE_OPERATORS.get(type(node.op))

        if operation is None:
            raise ValueError("Unsupported arithmetic operator")

        left = safe_evaluate(node.left)
        right = safe_evaluate(node.right)

        # Prevent excessive exponentiation
        if isinstance(node.op, ast.Pow):
            if abs(right) > 10 or abs(left) > 1_000_000:
                raise ValueError("Exponentiation limit exceeded")

        result = operation(left, right)

        if isinstance(result, complex):
            raise ValueError("Complex numbers are not supported")

        if abs(result) > 1e15:
            raise ValueError("Calculation result is too large")

        return result

    elif isinstance(node, ast.UnaryOp):
        operation = SAFE_OPERATORS.get(type(node.op))

        if operation is None:
            raise ValueError("Unsupported unary operator")

        return operation(safe_evaluate(node.operand))

    else:
        raise ValueError("Invalid mathematical expression")


def calculate(expression: str):
    """Calculate using a restricted expression parser."""

    if not isinstance(expression, str) or not expression.strip():
        raise ValueError("Expression must be a non-empty string")

    if len(expression) > 200:
        raise ValueError("Expression is too long")

    try:
        parsed = ast.parse(expression, mode="eval")
        result = safe_evaluate(parsed)

        return {
            "expression": expression,
            "result": result
        }

    except (SyntaxError, ValueError, ZeroDivisionError,
            OverflowError, TypeError) as error:
        raise ValueError(f"Invalid calculation: {error}") from error


# ==========================================
# 6. TOOL 4: DRAFT EMAIL
# ==========================================

def draft_email(to: str, subject: str, body: str):
    """Create a mock email draft. Does not send email."""

    if not all(
        isinstance(value, str) and value.strip()
        for value in (to, subject, body)
    ):
        raise ValueError(
            "to, subject and body must be non-empty strings"
        )

    return {
        "status": "draft_created",
        "to": to,
        "subject": subject,
        "body": body,
        "message": "Email draft created successfully. Not sent."
    }


# ==========================================
# 7. TOOL REGISTRY
# ==========================================

TOOL_REGISTRY = {
    "get_sales": get_sales,
    "search_kb": search_kb,
    "calculate": calculate,
    "draft_email": draft_email
}


# ==========================================
# 8. BONUS: APPROVAL METADATA
# ==========================================

TOOL_METADATA = {
    "get_sales": {
        "requires_approval": False
    },
    "search_kb": {
        "requires_approval": False
    },
    "calculate": {
        "requires_approval": False
    },
    "draft_email": {
        "requires_approval": True
    }
}


# ==========================================
# 9. EXECUTE TOOL
# ==========================================

def execute_tool(name: str, args: dict):
    """Find and safely execute a registered tool."""

    if name not in TOOL_REGISTRY:
        raise ValueError(f"Unknown tool: {name}")

    if not isinstance(args, dict):
        raise ValueError("Tool arguments must be a dictionary")

    tool_function = TOOL_REGISTRY[name]

    import inspect

    signature = inspect.signature(tool_function)

    required_arguments = [
        parameter_name
        for parameter_name, parameter in signature.parameters.items()
        if parameter.default is inspect.Parameter.empty
    ]

    missing_arguments = [
        argument
        for argument in required_arguments
        if argument not in args
    ]

    if missing_arguments:
        raise ValueError(
            f"Missing arguments for {name}: {missing_arguments}"
        )

    unexpected_arguments = [
        argument
        for argument in args
        if argument not in signature.parameters
    ]

    if unexpected_arguments:
        raise ValueError(
            f"Unexpected arguments for {name}: {unexpected_arguments}"
        )

    if TOOL_METADATA[name]["requires_approval"]:
        return {
            "status": "approval_required",
            "tool": name,
            "arguments": args,
            "message": "Human approval is required before execution."
        }

    return tool_function(**args)


# ==========================================
# 10. JSON TOOL DESCRIPTIONS
# ==========================================

def tool_descriptions():
    """Create JSON schemas for LLM function calling."""

    schemas = [
        {
            "type": "function",
            "function": {
                "name": "get_sales",
                "description": "Get total sales for a month.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "month": {
                            "type": "string",
                            "description": "Month name"
                        }
                    },
                    "required": ["month"],
                    "additionalProperties": False
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "search_kb",
                "description": "Search company knowledge base.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "Search query"
                        }
                    },
                    "required": ["query"],
                    "additionalProperties": False
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "calculate",
                "description": "Perform safe arithmetic calculations.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "expression": {
                            "type": "string",
                            "description": "Arithmetic expression"
                        }
                    },
                    "required": ["expression"],
                    "additionalProperties": False
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "draft_email",
                "description": "Create an email draft. Requires human approval.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "to": {"type": "string"},
                        "subject": {"type": "string"},
                        "body": {"type": "string"}
                    },
                    "required": ["to", "subject", "body"],
                    "additionalProperties": False
                }
            }
        }
    ]

    return schemas


# ==========================================
# 11. DIRECT TOOL TESTING
# ==========================================

def test_tools():

    print("\n" + "=" * 55)
    print("WEEK 8 DAY 1 - TASK 2: TOOL REGISTRY")
    print("=" * 55)

    # Test 1: Get sales
    print("\nTEST 1: GET SALES")
    print(execute_tool(
        "get_sales",
        {"month": "March"}
    ))

    # Test 2: Search knowledge base
    print("\nTEST 2: SEARCH KNOWLEDGE BASE")
    print(execute_tool(
        "search_kb",
        {"query": "leave policy"}
    ))

    # Test 3: Calculate
    print("\nTEST 3: CALCULATOR")
    print(execute_tool(
        "calculate",
        {"expression": "482000 * 0.12"}
    ))

    # Test 4: Draft email
    print("\nTEST 4: DRAFT EMAIL")
    print(execute_tool(
        "draft_email",
        {
            "to": "manager@company.com",
            "subject": "Sales Report",
            "body": "March sales were 482000."
        }
    ))

    # Test 5: Unknown tool
    print("\nTEST 5: UNKNOWN TOOL")

    try:
        execute_tool("delete_everything", {})
    except ValueError as error:
        print("Error:", error)

    # Test 6: Missing argument
    print("\nTEST 6: MISSING ARGUMENT")

    try:
        execute_tool("get_sales", {})
    except ValueError as error:
        print("Error:", error)

    # Test 7: Unsafe calculation
    print("\nTEST 7: UNSAFE CALCULATION")

    try:
        execute_tool(
            "calculate",
            {"expression": "__import__('os').system('dir')"}
        )
    except ValueError as error:
        print("Error:", error)

    # Test 8: Approval metadata
    print("\nTEST 8: APPROVAL CHECK")
    print(json.dumps(TOOL_METADATA, indent=4))

    # Test 9: JSON schemas
    print("\nTEST 9: JSON TOOL SCHEMAS")
    print(json.dumps(tool_descriptions(), indent=4))

    print("\n" + "=" * 55)
    print("ALL DIRECT TESTS COMPLETED")
    print("=" * 55)


# ==========================================
# 12. MAIN
# ==========================================

if __name__ == "__main__":
    test_tools()
