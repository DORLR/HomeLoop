# Applicability

Two questions decide whether a (home, task, body) triple belongs in the
benchmark, and they are answered in different places.

**Applicable** is static. It needs no Isaac, no Kit and no simulation: the home
and task files, the catalog, and a home built on an in-memory USD stage, in
about a second. A triple the check refuses never runs.

**Feasible** is answered by a run, and only for what the check let through. The
scripted oracle succeeding is the proof that a task can be done in that home on
that body. An oracle run that fails is read by a person once, from its videos,
and is either a bug to fix or a triple recorded as infeasible.

Model agents are scored on triples the oracle has passed, so a model's failure
is the model's.

## What the check judges

| question | refuses with |
| --- | --- |
| does the home define every id the task and its scenario name? | `'evening_medicine' needs ids 'sd_6a46cb890af62369e308f1cb04e8d0e0' does not have: primary_bedroom_nightstand` |
| does a grasp on what the robot must carry fit these hands? | `carry parcel: no grasp on it fits these hands` |
| can the robot get into the room the thing is in? | `carry towel: no way into the bathroom at this size` |
| standing as close to it as it can, does the arm solve the grasp? | `carry jeans: out of reach; its hand stops 0.02 m short` |

A task's needs come from its success criteria, through the types on each check's
arguments. `holding`, `on`, `in`, `within_reach` and `indoors` take `Carried`
ids; `on` takes a `Surface` and `in` a `Container`. Parsing a task collects its needs exactly as it collects its ids.
Checks under `not` or `any` collect none, since neither has to hold on its own.

The world judged is the one the scenario sets up. A thing a person holds is
judged on its grasp alone, because where they will offer it comes from their
activity. The room question is asked on the home's own grid, at this body's
footprint, with doors open: a locked door is something the agent opens through
the hub, while a doorway too narrow for the body is not.

The robot is put where it can get closest, which is more room than the runtime
gives itself. A refusal therefore means no body position could have done it,
and an applicable verdict is a claim the oracle still has to prove.

## What it does not judge

Each of these is reported per triple, by name, beside the verdict, and lands in
`result.json` so a failed run can be attributed.

| not judged | why |
| --- | --- |
| placing a thing on or into something | no case is known of a body that can lift a thing and not put it down |
| reaching a thing in someone's hands | where they offer it comes from their activity, not from the scenario |
| handing a thing to a person | the same, for where the person stands |
| recognising a person | a head's height depends on the posture they are in when the robot arrives |
| a camera capturing a thing | perception's own gates are the ground truth, and a geometric model of them is not |
| seeing into a drum, a fridge or a drawer | measured across four homes and it separated none of them |
| turning a stove off, opening, pouring | no check expresses them, and no body has failed one |
| the horizon and the budget | what a task costs depends on the policy |

Anything that goes wrong because of what the robot itself did — the bathroom
door it opened standing where it needed to stand — is a policy problem, not
something a check can see in advance.

## Running it

`scripts/applicable.py` sweeps homes, tasks and bodies and prints a row each:
applicable (with what it could not check), refused (with the reason), or broken,
which means the home did not build and is a bug to fix rather than a verdict.
`--jobs` spreads the triples over that many processes, each with its own stage,
and the rows come back in the order they were asked for. It touches no GPU, so
it costs a sim running beside it nothing.
`run_episode` runs the same check before it builds a stage and raises
`Inapplicable`.

Nothing else in a process that will host Kit may import the checker. It imports
pxr, and a standalone USD loaded before SimulationApp collides with Isaac's own:
importing it before SimulationApp starts segfaults. run_episode imports it only
after the app has started, where pxr is already Kit's.

## The answers it reproduces

Measured offline with `usd-core` and no Kit, seed 0. A triple costs 0.7 s on
average: 0.13 s of it is reading the four config files, and a grasp the arm
cannot solve costs about ten, because the solver tries the spot, twelve shuffles
along the heading, and every pose the body declares as a seed before it gives
up. The check stops at the first refusal, so a triple pays that once.

| triple | verdict | agrees with |
| --- | --- | --- |
| `house`, `answer_delivery` and `bring_in_package`, G1 EDU, TIAGo, Spot, Stretch | refused, no grasp fits these hands | the suite's refusals |
| `house`, the same two tasks, G1-D | applicable | the suite's passes |
| `house`, `empty_the_dryer`, every body | applicable | all five pass it in the suite |

A refusal stands on the check alone and nothing re-runs it: the three questions
are clean, so a body they turn away is turned away. Runs are for the applicable
triples.

The numbers move whenever a home is regenerated or a task changes, so refresh
them rather than trust them: `scripts/applicable.py --jobs 12` prints every row
and writes them all to `--output`. The rows themselves are not kept in the repo;
two minutes of CPU is cheaper than a file that rots.
