import numpy as np

Addition_Default = 80
Subtraction_Default = 50
Multiplication_Default = 1.5
Division_default = 2

operations = ("Addition", "Subtraction", "Multiplication", "Division")


def average_brightness(image):
    return np.mean(image)


def add(image, value=Addition_Default):
    return np.clip(image.astype(float) + value, 0, 255).astype(np.uint8)


def subtract(image, value=Subtraction_Default):
    return np.clip(image.astype(float) - value, 0, 255).astype(np.uint8)


def multiply(image, value=Multiplication_Default):
    return np.clip(image.astype(float) * value, 0, 255).astype(np.uint8)


def divide(image, value=Division_default):
    if value == 0:
        raise ValueError("Division by zero is not possible.")
    return (image / value).astype(np.uint8)


def apply_operation(image, operation, value):
    functions = {
        "Addition": add,
        "Subtraction": subtract,
        "Multiplication": multiply,
        "Division": divide,
    }
    if operation not in functions:
        raise ValueError(f"Unknown arithmetic operation: {operation!r}")
    return functions[operation](image, value)
