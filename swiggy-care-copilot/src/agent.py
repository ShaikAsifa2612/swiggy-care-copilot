"""Part E: Perceive, Reason, Act, Observe.

Run:  python -m src.agent     (runs the scripted session and the scenarios, writes docs/agent_report.md)
"""
import re

import pandas as pd

from src import tools
from src.llm import build_prompt, mock_llm
from src.memory import Memory, count_tokens
from src.rag import min_score
from src.text import classify_ticket

ANY_ORDER = re.compile(r"\bORD[-_]?\d\w*", re.I)
MEMORY_QUESTION = re.compile(r"\b(remind me|what did i|did i ask|what is my name|which order)\b", re.I)
LATE_WORDS = re.compile(r"\b(late|delay(ed)?|compensation|compensate|waiting|wait|credit)\b", re.I)
POLICY_WORDS = re.compile(r"\b(refund|cancel\w*|promo|coupon|fee|cash|member\w*|number|app|missing|wrong|cold|stale)\b", re.I)
INTRODUCTION = re.compile(r"\b(I am|My name is)\b")
QUESTION = re.compile(r"\?|^\s*(how|can|do|does|is|what|where|when|will|why)\b", re.I)


def new_session() -> Memory:
    return Memory()


def _result(answer, trace, session, recalled, dropped):
    session.add("AI", answer)
    view = session.history_for_prompt()
    return {"answer": answer, "trace": trace, "recalled": recalled,
            "buffer_tokens": sum(count_tokens(t["text"]) for t in view),
            "older_turns_dropped": dropped or len(view) < len(session.buffer)}


def run_agent(message: str, session: Memory) -> dict:
    """Answer one customer message and return {"answer", "trace", ...}."""
    trace = []

    def note(thought, action="none", action_input=None, observation=None):
        trace.append({"thought": thought, "action": action, "action_input": action_input or "",
                      "observation": observation if observation is not None else ""})

    def call(thought, name, argument):
        observation = getattr(tools, name)(argument)
        note(thought, name, argument, observation)
        return observation

    message = (message or "").strip()
    # Reason: validate before acting
    if not message:
        note("The message is empty, so no tool is called.")
        return {"answer": "Sorry, I did not receive a message. Please tell me how I can help.", "trace": trace,
                "recalled": [], "buffer_tokens": 0, "older_turns_dropped": False}

    # Perceive
    found = ANY_ORDER.search(message)
    order_id = found.group(0) if found else None
    recalled = session.recall(message, k=2)  # before adding the current turn
    session.add("user", message)
    if order_id and not tools.ORDER_ID.fullmatch(order_id):
        note(f"'{order_id}' is not ORD followed by six digits, so no tool is called.")
        return _result(f"Sorry, '{order_id}' is not a valid order ID. It should be ORD followed by six digits.",
                       trace, session, recalled, False)

    category, confidence = classify_ticket(message)
    facts = session.facts
    remembered = False
    if not order_id and LATE_WORDS.search(message) and not MEMORY_QUESTION.search(message):
        order_id = facts.get("last_order_id")
        remembered = order_id is not None
    perceived = f"category={category} ({confidence:.2f}), order_id={order_id or 'none'}"
    facts_text = (f"Your name is {facts.get('name', 'not known')}, you are from {facts.get('city', 'not known')}, "
                  f"and the last order you mentioned is {facts.get('last_order_id', 'none')}.")
    chunks, extra, sufficient = [], [], True

    if MEMORY_QUESTION.search(message):
        note(f"{perceived}. This asks about the conversation, so use memory and no tool.")
        if re.search(r"\bwhat did i\b|\bdid i ask\b", message, re.I) and recalled:
            best = recalled[0]
            chunks = [{"id": "MEMORY", "text": f"In turn {best['turn']} you asked: \"{best['text']}\""}]
        else:
            chunks = [{"id": "MEMORY", "text": facts_text}]
    elif order_id:
        source = "remembered order" if remembered else "order ID in the message"
        details = call(f"{perceived}. There is a well-formed {source}, so look it up.", "get_order_details", order_id)
        if "error" in details:
            return _result(f"Sorry, I could not find order {order_id}. Please check the ID and try again.",
                           trace, session, recalled, False)
        pay = call("Check delay compensation under P01.", "check_delay_compensation", order_id)
        risk = call("A valid order ID, so also score its refund risk.", "predict_refund_risk", order_id)
        outcome = (f"you get an INR {pay['compensation_inr']} wallet credit, added automatically within 24 hours"
                   if pay["compensation_inr"] else "no delay credit applies, as it starts at 30 minutes late")
        policy = []
        if not remembered and QUESTION.search(message) or remembered and "?" in message:
            found_policies = call("The message asks a question, so also search the policies.", "search_policy",
                                  message)["results"]
            policy = [{"id": r["chunk_id"], "text": r["text"]} for r in found_policies]
        chunks = [{"id": "P01", "text": f"Order {order_id} was promised in {details['promised_eta_min']} minutes and "
                                        f"took {details['actual_delivery_min']}, a delay of {pay['delay_min']} minutes: "
                                        f"{outcome}."}]
        extra = [{"id": "P12", "text": f"Internal: refund risk {risk['risk_probability']}, high={risk['high_risk']}."}] + policy
        if policy and POLICY_WORDS.search(message) and not LATE_WORDS.search(message):
            chunks, extra = policy, chunks + extra[:1]
    elif INTRODUCTION.search(message) and not QUESTION.search(message):
        note(f"{perceived}. The customer is introducing themselves; store the facts.")
        chunks = [{"id": "MEMORY", "text": f"Hello {facts.get('name', 'there')}, how can I help you today? "
                                           f"I have noted that you are from {facts.get('city', 'an unknown city')}."}]
    else:
        result = call(f"{perceived}. No order ID, so search the care policies.", "search_policy", message)["results"]
        sufficient = result[0]["score"] >= min_score()
        chunks = [{"id": r["chunk_id"], "text": r["text"]} for r in result]

    # Observe: everything goes into the prompt, the deciding chunk first
    context = chunks + extra
    context.append({"id": "MEMORY", "text": "Key facts: " + facts_text})
    context += [{"id": "MEMORY", "text": f"Recalled turn {r['turn']} (score {r['score']}): {r['text']}"}
                for r in recalled]
    history = session.history_for_prompt()
    answer = mock_llm(build_prompt(message, context, history, sufficient))
    note("Answer from the first context chunk.", "mock_llm", "prompt with context, key facts, history and recall",
         answer)
    return _result(answer, trace, session, recalled, False)


SCRIPT = [
    "Hi, I am Aarav from Pune.",
    "My order ORD000266 was very late.",
    "Will I get any compensation for it?",
    "Also what is the refund timeline for UPI?",
    "Can I use two promo codes next time?",
    "How do I change my registered mobile number?",
    "Do Gold members get free delivery?",
    "The app freezes on the cart page.",
    "What is the cancellation fee after the restaurant accepts?",
    "Is Cash on Delivery allowed for a 2500 rupee order?",
    "Remind me which order I complained about and what is my name?",
    "What did I ask earlier about changing my number?",
]

SCENARIOS = [  # message, expected delay, expected INR
    ("ORD000266 was delivered so late, what do I get?", 104, 100),
    ("Order ORD000047 arrived late", 58, 50),
    ("ORD000009 reached after a long wait", 30, 50),
    ("ORD000001 was a bit late", 29, 0),
    ("ORD000002 was fine, just checking the status", 8, 0),
    ("ORD999999 never reached me", None, None),
    ("Where is ORD00026?", None, None),
    ("How long does a card refund take?", None, None),
]


def _tools_called(result) -> list:
    return [t["action"] for t in result["trace"] if t["action"] not in ("none", "mock_llm")]


def main() -> None:
    session = new_session()
    blocks = []
    for number, message in enumerate(SCRIPT, 1):
        r = run_agent(message, session)
        recalled = "; ".join(f"turn {t['turn']} (score {t['score']})" for t in r["recalled"]) or "none"
        supplied = ""
        if number == 3:
            supplied = "- Order ID supplied by: key facts (last_order_id)\n"
        if number == 11:
            supplied = "- Answer supplied by: key facts\n"
        if number == 12:
            supplied = "- Answer supplied by: vector memory\n"
        blocks.append(f"### Turn {number}\n\n- User: {message}\n- Answer: {r['answer']}\n"
                      f"- Tools: {', '.join(_tools_called(r)) or 'none'}\n- Buffer view: {r['buffer_tokens']} tokens\n"
                      f"- Older turns dropped from view: {'yes' if r['older_turns_dropped'] else 'no'}\n"
                      f"- Recalled turns: {recalled}\n{supplied}")

    rows = []
    for number, (message, delay, amount) in enumerate(SCENARIOS, 1):
        r = run_agent(message, new_session())
        called = _tools_called(r)
        observations = {t["action"]: t["observation"] for t in r["trace"]}
        pay = observations.get("check_delay_compensation", {})
        if number <= 5:
            ok = pay.get("delay_min") == delay and pay.get("compensation_inr") == amount
        elif number == 6:
            ok = called == ["get_order_details"]
        elif number == 7:
            ok = called == []
        else:
            ok = "search_policy" in called and r["answer"].endswith("[P02]")
        rows.append({"#": number, "message": message, "tools called": ", ".join(called) or "none",
                     "delay": pay.get("delay_min", "-"), "INR": pay.get("compensation_inr", "-"),
                     "answer": r["answer"], "matches expected": "yes" if ok else "NO"})

    invalid = []
    for label, message in [("malformed ID", "Where is ORD00026?"), ("empty message", "   "),
                           ("unknown ID", "ORD999999 never reached me")]:
        r = run_agent(message, new_session())
        invalid.append({"case": label, "tools called": ", ".join(_tools_called(r)) or "none", "answer": r["answer"]})

    report = f"""# Agent report

## Rule table (checked in this order)

| condition | action |
|:--|:--|
| message empty | refuse, no tool |
| order ID present but not ORD + six digits | refuse, no tool |
| asks about the conversation (remind me, what did I, my name, which order) | answer from memory, no tool |
| well-formed order ID, or lateness/compensation words and a remembered order | get_order_details, check_delay_compensation, predict_refund_risk |
| ... and the message also asks a question | search_policy as well; its result leads the answer only if the question is about refunds, cancellation, promo, cash, membership, account, app or item problems and not about lateness |
| ... and the order is not found | only get_order_details, then refuse |
| introduction with no question | store facts and greet |
| anything else | search_policy |

The ticket category from classify_ticket is recorded in the Thought. A message without an order goes to the policy search whatever its class.

## Scripted session

{chr(10).join(blocks)}
## Scenarios (fresh session each)

{pd.DataFrame(rows).to_markdown(index=False)}

## Invalid input

{pd.DataFrame(invalid).to_markdown(index=False)}

## Single agent or several

One agent is used because there are only four tools and a short rule table, so one loop is easy to test and trace.
All steps share the same memory, so nothing has to be handed between agents.
It would be worth splitting if the tools grew many times over, or if teams needed to change their parts separately.
A split would be: a triage agent (classifies and validates, hands over message, category and order ID);
an order agent (looks up orders and compensation, hands over order facts);
a policy agent (retrieves and cites policy, hands over chunks and scores);
and a reply agent (writes the answer from those results and the memory facts).
"""
    with open("docs/agent_report.md", "w") as f:
        f.write(report)
    print(pd.DataFrame(rows)[["#", "tools called", "delay", "INR", "matches expected"]].to_string(index=False))


if __name__ == "__main__":
    main()
