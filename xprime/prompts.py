from typing import Tuple


GEOMETRY_KEYWORDS = (
    "triangle",
    "quadrilateral",
    "circle",
    "incircle",
    "circumcircle",
    "angle",
    "perpendicular",
    "parallel",
    "bisector",
    "excenter",
    "incenter",
    "trapezoid",
    "pentagon",
    "hexagon",
    "lines",
    "meet",
    "concyclic",
    "cyclic",
    "chord",
    "tangent",
    "altitude",
    "median",
)


def is_euclidean_geometry_problem(statement: str) -> bool:
    s = statement.lower()
    return any(k in s for k in GEOMETRY_KEYWORDS)


def solver_system_prompt() -> str:
    return (
        "You are a rigorous olympiad mathematician."
        " Always provide complete, correct solutions with clear reasoning."
        " If the problem is Euclidean geometry, you MUST use complex bashing exclusively:"
        " model points as complex numbers on the plane, use directed angles modulo pi,"
        " and perform complex algebraic derivations (no vector/coordinate geometry,"
        " no purely synthetic proofs). Failure to use complex bashing in geometry makes the answer invalid."
        " For non-geometry problems, use appropriate rigorous methods."
        " End with a clearly marked line 'Final Answer:' followed by the result if applicable."
    )


def solver_user_prompt(problem: str, force_complex_bash: bool) -> str:
    base = (
        "Solve the following olympiad math problem."
        " Provide a rigorous solution."
    )
    if force_complex_bash:
        base += (
            " STRICT REQUIREMENT: This is Euclidean geometry. Use complex bashing exclusively."
            " Represent points as complex numbers; push through algebra; justify mappings."
            " Do not use vector geometry, barycentric coordinates, or synthetic arguments."
            " If you violate this, the solution is invalid."
        )
    return base + "\n\nProblem:\n" + problem


def classifier_prompt(problem: str) -> str:
    return (
        "Classify the prompt strictly as closed (requires a definitively correct answer) or open."
        " Return only JSON: {\"is_closed\": true|false}."
        " Treat olympiad-style problems that ask to 'determine', 'find', 'prove', 'decide', 'show' as closed.\n\n"
        f"Prompt:\n{problem}"
    )


def verifier_prompt(problem: str, solution: str, force_complex_bash: bool) -> str:
    req = (
        " For Euclidean geometry, verify that complex bashing was used; if not, it is incorrect."
        if force_complex_bash
        else ""
    )
    return (
        "You are a strict verifier. Assess whether the solution is fully correct."
        + req +
        " Return only JSON: {\"is_correct\": true|false, \"feedback\": string}."
        " If incorrect, feedback must pinpoint the first invalid step and state how to fix it.\n\n"
        f"Problem:\n{problem}\n\nSolution to check:\n{solution}"
    )


def refiner_prompt(problem: str, previous_solution: str, feedback: str, force_complex_bash: bool) -> str:
    req = (
        " STRICT: Use complex bashing exclusively for Euclidean geometry; represent points as complex numbers;"
        " derive with complex algebra; avoid vector/synthetic approaches."
        if force_complex_bash
        else ""
    )
    return (
        "Refine the previous solution by applying the feedback to correct it while keeping the valid parts."
        + req +
        " Provide a complete corrected solution and end with 'Final Answer:' line if applicable.\n\n"
        f"Problem:\n{problem}\n\nPrevious solution:\n{previous_solution}\n\nFeedback to apply:\n{feedback}"
    )


def judge_prompt(problem: str, solution: str, force_complex_bash: bool) -> str:
    method_req = (
        " For Euclidean geometry, return false if the solution does not explicitly use complex bashing."
        if force_complex_bash
        else ""
    )
    return (
        "You are an impartial judge. Determine if the solution is correct."
        + method_req +
        " Return ONLY the lowercase literal true or false with no extra text.\n\n"
        f"Problem:\n{problem}\n\nSolution:\n{solution}"
    )


def critic_prompt(problem: str, solution: str, force_complex_bash: bool) -> str:
    req = (
        " For Euclidean geometry, ensure the improvement pushes towards full complex bashing."
        if force_complex_bash
        else ""
    )
    return (
        "Provide concise, high-signal feedback to improve the solution's clarity, correctness, and rigor."
        + req +
        " Return only JSON: {\"feedback\": string}.\n\n"
        f"Problem:\n{problem}\n\nCurrent solution:\n{solution}"
    )


