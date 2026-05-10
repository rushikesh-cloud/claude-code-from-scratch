import math


def get_number(prompt: str) -> float:
    while True:
        try:
            return float(input(prompt))
        except ValueError:
            print("Please enter a valid number.")


def calculate() -> None:
    print("Calculator")
    print("For sin/cos/exp, only the first number is used.")

    num1 = get_number("Enter first number: ")
    operation = input(
        "Choose operation (add, sub, mul, div, exp, sin, cos): "
    ).strip().lower()

    result = None

    if operation in {"add", "sub", "mul", "div", "exp"}:
        num2 = get_number("Enter second number: ")

        if operation == "add":
            result = num1 + num2
        elif operation == "sub":
            result = num1 - num2
        elif operation == "mul":
            result = num1 * num2
        elif operation == "div":
            if num2 == 0:
                print("Cannot divide by zero.")
                return
            result = num1 / num2
        elif operation == "exp":
            result = math.pow(num1, num2)
    elif operation == "sin":
        result = math.sin(num1)
    elif operation == "cos":
        result = math.cos(num1)
    else:
        print("Invalid operation.")
        return

    print(f"Result: {result}")


if __name__ == "__main__":
    calculate()
