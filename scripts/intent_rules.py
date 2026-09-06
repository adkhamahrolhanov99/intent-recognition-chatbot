"""The keyword rules used as the weak labeller.

Eight intent classes, 39 regular expressions between them. A message is labelled
with a class when at least one of that class's patterns matches it. Two or more
matches from the same class gives confidence 1.0, a single match gives 0.7, and
classes are tried in the order written below, most specific first, so a message
containing both an escalation cue and a general question is labelled escalation.
Messages matching nothing are dropped.

These rules assign a label to 30.9% of the message pool and agree with the
hand-annotated test set on 26.63% of it. That second number is the reason the
thesis evaluates against hand annotation rather than against these rules.
"""
import re

INTENT_RULES = {
    "escalation": [
        r"\b(speak|talk|chat)\s+(to|with)\s+(a\s+)?(manager|supervisor|human|agent|person|representative|rep)\b",
        r"\b(need|want|require)\s+(a\s+)?(human|person|agent|manager|supervisor)\b",
        r"\bmanager\b.*\bnow\b",
        r"\bescalat",
        r"\bthis\s+is\s+(unacceptable|outrageous|ridiculous)",
        r"\blegal\s+action\b",
        r"\bsue\b",
        r"\burgent(ly)?\b.*\b(help|assist|contact)\b",
    ],
    "cancellation": [
        r"\b(cancel|cancell)(ation|ing|ed|my|the|this|service|subscription|account|order)?\b",
        r"\b(unsubscribe|opt.?out|close\s+(my\s+)account|terminate|discontinue)\b",
        r"\bstop\s+(my\s+)?(service|subscription|plan|account)\b",
    ],
    "refund_request": [
        r"\b(refund|reimburse|money\s+back|compensation|compensat)\b",
        r"\b(charge(d|s)?|fee|payment|billed?|overcharg)\b.*\b(wrong|incorrect|twice|again|unauthorized)\b",
        r"\bcharg(ed|e)\s+(me\s+)?twice\b",
        r"\bdispute\s+(a\s+)?(charge|transaction|payment)\b",
    ],
    "tracking": [
        r"\b(where\s+is|track(ing)?|status\s+of)\s+(my\s+)?(order|package|parcel|shipment|delivery)\b",
        r"\border\s+(#\w+|number)\b",
        r"\bdelivery\s+(status|update|time|eta|date|expected)\b",
        r"\bnot\s+(arrived?|delivered?|received?)\b",
        r"\bstill\s+(waiting|haven.t\s+received)\b",
    ],
    "technical_issue": [
        r"\b(error|bug|glitch|crash(ing|ed)?|broken|not\s+working|doesn.t\s+work|won.t\s+(load|open|connect))\b",
        r"\b(app|website|site|service|system|server)\s+(is\s+)?(down|offline|unavailable|not\s+responding)\b",
        r"\bkeep(s|ing)?\s+(crash|freez|looping|buffering)\b",
        r"\b(404|500|503|timeout|connection\s+(error|refused|timed?\s+out))\b",
        r"\bcan.?t\s+(log\s*in|sign\s*in|access|connect|load|open)\b",
    ],
    "feedback": [
        r"\b(love|great|amazing|excellent|fantastic|wonderful|awesome|perfect|brilliant|outstanding)\b.{0,40}(service|app|support|team|product|update)\b",
        r"\b(thank(s|ing|you)|appreciate|grateful)\b",
        r"\bgood\s+job\b",
        r"\bkeep\s+up\s+the\s+good\s+work\b",
        r"\b(5|five)\s+(star|stars|rating)\b",
        r"\bhighly\s+recommend\b",
    ],
    "complaint": [
        r"\b(terrible|horrible|awful|worst|disgusting|pathetic|useless|disappointment|frustrated?|disgrace)\b",
        r"\b(never|stop|refuse|won.t)\s+(use|buy|recommend|trust)\b",
        r"\bthis\s+is\s+(a\s+)?(joke|disgrace|scam|fraud|ridiculous|unacceptable)\b",
        r"\bwasted?\s+(my\s+)?(time|money|hours?|days?)\b",
        r"\b(still\s+)?no\s+(response|reply|help|update|fix)\b.{0,20}(days?|weeks?|hours?)\b",
    ],
    "inquiry": [
        r"\b(how|what|when|where|why|which|who|can\s+you|could\s+you|do\s+you|does\s+it|is\s+it|are\s+you)\b.{0,60}\?",
        r"\b(info|information|details?|explain|tell\s+me|help\s+(me\s+)?understand)\b",
        r"\b(how\s+do\s+I|how\s+to|what\s+is|what.s\s+the)\b",
    ],
}
N_PATTERNS = sum(len(v) for v in INTENT_RULES.values())
