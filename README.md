# Selective Ticket Router

Route an English SaaS support ticket to **billing**, **access**, **export**, or **integration**. If the classifier's top score is too low, return **review** instead. This is a queue recommendation, not an action on a customer's account.

**Result:** on 32 held-out fictional tickets, the model automatically routed 13, all correctly, and sent 19 to review. Forcing the same classifier to route everything made 11 mistakes. Those 13 automated decisions are far too few to establish real-world accuracy.

| Policy | Auto-routed | Reviewed | Misrouted | Total cost |
|---|---:|---:|---:|---:|
| Always route | 32/32 | 0 | 11 | 44 |
| Selective routing | 13/32 | 19 | 0 | **19** |
| Always review | 0/32 | 32 | 0 | 32 |

The cost is illustrative: a misroute costs 4 units, a human review costs 1. On a separate 8-ticket challenge set with ambiguous, multi-intent, and out-of-scope requests, only **1 of 8** was auto-routed. For example, an export ticket mentioning a Slack notification went to review. Handling fewer tickets is the price of being conservative.

## Quick start

With Python 3.12:

```sh
python -m venv .venv
# macOS/Linux: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m unittest -v
python router.py --evaluate
python router.py --text "I cannot sign in because I forgot my password"
python router.py --text "Are you speaking at a design conference?"
```

The example outputs are `access` and `review`, respectively. Inference returns the chosen decision, the best candidate, its score, and the threshold. [See the full evaluation](metrics.json) or [inspect the data](tickets.txt). No tokens, API calls, or external dataset are required.

## Why this design

- A union of word and character TF-IDF features feeds a regularized logistic regression. Word features capture queue terms; character features share evidence across spelling and morphological variants.
- The vectorizers and model see only the 40 training tickets. Review examples are **not** a fifth training class; they represent a human routing decision. The policy chooses a threshold of approximately **0.721** by minimizing the stated cost on 18 separate validation tickets. The test and challenge sets never enter that choice. Test results are reported with counts, not just percentages.
- Top model probability is a ranking score, **not** a calibrated probability of correct routing or a guarantee of detecting unseen requests. A misleading keyword can still earn a high score. I'd evaluate on de-identified historic tickets split by customer and time, monitor errors by queue, and enforce separate business rules for sensitive or multi-intent cases before any real rollout.

All 98 messages are authored fictional examples, not customer data. Review labels denote requests outside the four queues or requests that need more than one queue. The six tests cover decision boundaries, policy costs, duplicate-checking through the loader, and end-to-end routing accounting.
