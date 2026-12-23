"""Educational structured-output validation; mocked replies, no LLM or network.

The instructor's full six-mission contract, real prompt, cue parser and
transport logic are not reproduced. This demo rejects incomplete replies
strictly; production logs unresolved issues and may return a partial plan.
"""
import json


def validate(response, expected_tasks, requested_color):
    try:
        steps = json.loads(response)["steps"]
        if not isinstance(steps, list) or not all(isinstance(s, dict) for s in steps):
            raise ValueError("steps must be a list of objects")
    except (ValueError, KeyError, TypeError) as error:
        return None, f"Invalid structured output: {error}"
    if [step.get("task") for step in steps] != expected_tasks:
        return None, "Correct the missing, extra or out-of-order tasks."
    if any(set(s) != ({"task", "color"} if s["task"] == "cone" else {"task"})
           for s in steps):
        return None, "Unexpected or missing fields."
    for step in steps:
        if step["task"] == "cone" and step["color"] != requested_color:
            return None, "Use the color from the instruction."
    return steps, None


def request_plan(reply, expected_tasks, requested_color, max_attempts=3):
    feedback = ""
    for attempt in range(1, max_attempts+1):
        plan, error = validate(reply(feedback), expected_tasks, requested_color)
        if error is None:
            return plan, attempt
        feedback = error
    raise ValueError(f"No valid answer: {feedback}")


def demo():
    # Explicit scripted stand-in for model output; not an LLM evaluation.
    responses = iter([
        '{"steps":[{"task":"cone","color":"blue"},{"task":"soccer"}]}',
        '{"steps":[{"task":"cone","color":"green"},{"task":"soccer"}]}',
    ])

    def mock_reply(feedback):
        if feedback:
            print("Feedback:", feedback)
        return next(responses)

    plan, attempts = request_plan(mock_reply, ["cone", "soccer"], "green")
    print(f"Accepted on attempt {attempts}: {plan}")
    return plan, attempts


if __name__ == "__main__":
    demo()
