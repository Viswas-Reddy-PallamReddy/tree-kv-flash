# Speaker notes: "Which tree-search KV deserves a flash write?"

Long version. Every slide has four parts:
- **Say:** a script you can speak.
- **Understand:** what each element on the slide means and where the numbers come from.
- **If asked:** likely questions.
- **Trim:** a priority label.
  - **CORE:** the story breaks without it.
  - **SHORT:** 1–2 sentences are enough.
  - **SKIP-OK:** can be clicked past.

For 8–10 minutes, speak the CORE slides at length and give everything else one line.

Key terms used throughout:
- **KV cache:** for every token the model has read, each layer stores a key and a value vector. Later tokens attend to them, so the model never has to re-read the text.
- **Prefix:** the shared beginning of several token sequences. Its KV is identical for all of them, so it can be computed once and reused (prefix caching).
- **Eviction:** when the GPU's KV pool is full, some KV must leave fast memory. It is then kept elsewhere (written to SSD) or dropped. If dropped and needed again, it is recomputed: the model re-reads those tokens (prefill).
- **Endurance:** NAND flash survives a limited number of program/erase (P/E) cycles. Every byte written uses up drive life.
- **Belady / optimal:** the offline policy that knows the future. It evicts the item whose next use is furthest away, and writes only what will actually come back. It can't be built in practice, but it's the best any policy could do.

---

## 1. Cover: "Which tree-search KV deserves a flash write?" (CORE, ~20 s)

**Say:**
"LLMs now reason by branching: they explore many partial solutions and keep the best. Every branch has a KV cache, and it doesn't fit in GPU memory. The question we asked is which of that KV deserves to be written to an SSD, given that every write costs flash endurance."

**Understand:**
- The tree picture is the whole talk in one image. Shallow nodes are hot, so they're kept in fast memory. A middle band is warm, so it's written to SSD. Deep nodes are cold, so they're dropped.
- That's the result we reach on slide 20, for MCTS.
- Subtitle: "endurance-aware KV caching for branching LLM inference".

**Introduce:** P Viswas Reddy and Tanikonda Vyshnavi; course instructor Dr. Priyesh Shukla.

---

## 2. "Branching inference: explore many paths, keep the best" (CORE, ~45 s)

**Say:**
"Normally a model writes one answer, top to bottom: one chain. With branching, it writes many partial solutions that share a beginning, and a scorer decides which ones to continue. That's the tree on the right."

"Three words we'll use all talk:
- A **node** is one reasoning step: the text up to a blank line.
- A **process reward model**, or PRM, scores every step.
- The **search method** decides which node to extend next, which to abandon, and how to pick the final answer."

"From a systems view, a node's KV cache is just its parent's KV plus its own step. Children reuse the parent's KV through prefix caching, but only while it's still in memory. With hundreds of branches waiting for their turn, it often isn't."

**Understand:**
- **Picture legend:** "extended (KV reused)" means the node got children, so its KV was read again. "Never extended" means its KV was made and never used again. "Answer" means a leaf that produced a final answer.
- **Why a node is a step:** the prompt asks the model to write "## Step 1: …", "## Step 2: …" separated by blank lines. We stop generation at the blank line (`stop="\n\n"`). That's the unit the PRM scores, and it's the standard format from Snell et al. and Hugging Face's search-and-learn.
- **Bottom line on the slide:** "Every open branch keeps its whole prefix KV alive while it waits for its turn." That is where the memory pressure comes from.

**If asked:**
- **"Is a node a sub-question?"** No. It's a reasoning step. Sub-question decomposition is a different method (least-to-most, rStar). For the cache it makes no difference: a node is the KV of the tokens it added.
- **"Why not tokens or whole solutions?"** Tokens: there's no per-token score, and you'd have thousands of nodes. Whole solutions: that collapses to best-of-N, with no branching mid-way.

---

## 3. "One chain is unreliable; a vote over many is not" (CORE, ~60 s)

**Say:**
"Why branch at all? Here's our measurement. We took 10 problems from AIME 2025, a hard math competition. For each one, R1-Distill-Llama-8B wrote 32 independent solutions. Each bar shows how many of the 32 got the right answer, and the dashed line is half."

"A single solution is right 48% of the time, basically a coin flip. If we take the most common answer across the 32, we get 8 of 10 problems right: 80%."

"The interesting rows are P1, P2, P5 and P9. Fewer than half the solutions are right there, yet the vote still wins. Wrong answers disagree with each other: one says 17, another 336, another 9. Right answers all agree. So the right answer is the most common one even with only 12 or 13 votes."

"But look at the cost: 32 times the tokens. That's 286 thousand tokens per problem, about 37 GB of KV cache for one problem. That's the memory problem we're attacking."

**Simple version (analogy):**
"Ask 32 students a hard question. The wrong ones each make a different mistake, but the right ones all write the same number. So even if only 13 are right, that answer gets the most votes. And if nobody knows it, as in P7, voting can't save you."

**Understand:**
- **48%:** (15+13+30+23+14+30+0+16+12+1) / 320 = 154/320 = 48.1%. This is the chance a randomly chosen single solution is correct.
- **80%:** 8 of 10 problem votes are correct.
- **The vote is a plurality, not a majority.** It needs more votes than any single wrong answer, not more than half.
- **P7 (0/32) and P10 (1/32):** voting can't create an answer the model almost never finds.
- **Temperature 0.6:** some randomness, so the 32 solutions differ.
- **37 GB:** 286k tokens × 128 KiB per token (R1-Distill-Llama-8B in bf16, from the model config: 32 layers × 8 KV heads × 128 dims × 2 for K and V × 2 bytes) = 37.5 GB.
  - Labelled "from the model config": it's derived, not measured on the GPU.
- **Published support (right column):**
  - Snell et al. (arXiv 2408.03314): search at test time lets a small model beat a 14× larger one at equal compute.
  - rStar-Math (arXiv 2501.04519): MCTS lifts a 7B model from 58.8% to 90.0% on MATH.

**If asked:**
- **"Only 10 problems?"** Yes. This slide is the motivation, not a benchmark. The published results above show the same effect at scale.

---

## 4. "Branching is used wherever answer quality matters" (SHORT, ~30 s)

**Say:**
"This isn't a niche trick. Branching shows up in six places. The common point at the bottom: many sequences share a prefix and are alive at the same time, so all their KV competes for the same GPU memory."

**The six areas (one line each):**
1. **Parallel thinking:** sample many full solutions and vote. DeepConf (arXiv 2508.15260) stops low-confidence traces early.
2. **Verifier-guided search:** a PRM scores every step. Beam or best-first search keeps the promising partial solutions.
3. **Tree search:** MCTS over reasoning steps for math (rStar-Math) and over proof steps in theorem proving (DeepSeek-Prover-V1.5).
4. **Code and agents:** generate many candidate programs or action sequences, run tests or tools, keep what passes (AlphaCode).
5. **RL training:** GRPO samples a group of answers per prompt and scores each against the group (DeepSeekMath). Tree rollouts share prefixes. So branching happens during training too, not just in serving.
6. **Serving engines already support it:** SGLang keeps a radix tree of shared prefixes and has a fork primitive. vLLM has prefix caching and parallel sampling.

---

## 5. "Best-of-N: many independent chains, then a vote" (SHORT, ~30 s)

This is the first of five method slides. Each method slide has the same layout:
- diagram;
- a real branch from our Llama-3.1-8B run, in orange;
- how it works;
- a reuse number.

**Say:**
"The simplest branching is best-of-N. Start N chains from the prompt. Each round, extend every unfinished chain by one step. A chain stops when it gives an answer. At the end, vote, weighting each chain by its PRM score."

"The orange branch is real. Problem: sum of the divisors of 284, excluding 284; the answer is 220. Step 1 lists the divisors, PRM score 0.75. Step 2 adds them wrongly to get 360, PRM 0.47. Best-of-N continues it anyway, because nothing is ever pruned. That's the weakness: you pay for bad chains until they finish."

"For the cache, about 100% of evicted KV is needed again, because every chain comes back next round. With 16 chains × 8 problems = 128 chains, they overflow the pool, so the question isn't which KV to keep but what order to run chains in."

**Understand:**
- **Our runs:** N = 16 chains, ≤ 40 rounds; Llama-3.1-8B and gemma-4-E4B; 40 problems from MATH-500 level 5 (the hardest level); RLHFlow Llama3.1-8B PRM; 8 problems at once sharing one pool.
- **"Reuse share: simulated on measured traces":** the requests are real; the cache is replayed offline (slide 17).
- **Why order matters:** if all 128 chains are active and the pool fits fewer, LRU evicts a chain just before it's needed again, which is the classic LRU loop pathology. The fix is on slide 24: run chains in groups that fit.

---

## 6. "Beam: keep the best k paths at every step" (SHORT, ~40 s)

**Say:**
"Beam search keeps the k best paths. Each step, every beam makes several children, the PRM scores them all, the best k survive and the rest are pruned at once. In the picture k is 2 with 3 children each; in our runs it's 4 beams × 4 children, so 16 candidates per step."

"Orange: step 1 lists the divisors 1, 2, 4, 71, 142, PRM 0.62. Step 2 sums them to 220, PRM 0.95. It survives and is the correct answer."

"For the cache: about 100% of evicted *live* KV comes back. 'Live' means a survivor's KV. Survivors are always extended at the very next step. Pruned branches die immediately, so they're freed, not evicted, and never need a write."

**Understand: why "≈100%" isn't a contradiction**
- Most KV beam makes is thrown away: 12 of 16 children every step. But it's thrown away instantly, so there's no keep/write/drop decision for it.
- The ≈100% only counts KV pushed out while still alive, which is survivors' prefixes. Beam always comes back for those.
- Slide 14 says the same as "≈100% (survivors)".

**If asked:**
- **"Then why does slide 19 still cut beam's SSD writes by 70%?"** "The ≈100% counts only *live* KV. The engine can't tell live from dead: to vLLM a pruned candidate is just a finished request whose blocks stay cached until they're evicted. Write-on-evict therefore writes pruned candidates' KV too, and that's 80–98% of what it writes (slides 10 and 21). The gate learns to drop those."
- **Our runs:** width 4 × 4 children, ≤ 120 expansions; Llama-3.1-8B and gemma-4-E4B; 30 problems.

---

## 7. "Best-first: always expand the best-scored open node" (SHORT, ~40 s)

**Say:**
"Best-first keeps every scored but unexpanded node in a priority queue. It always pops the highest PRM score, anywhere in the tree, expands it, scores the children and pushes them back. The numbers in the picture are the expansion order: it dives down one path, hits a dead end, then jumps to the best open node elsewhere."

"Orange: step 1 'divisors below 284', PRM 0.73; step 2 'sum = 220', PRM 0.93."

"For the cache this is the opposite of beam: only 2 to 13% of evicted KV comes back. The search dives deep, median depth 14 to 17, and rarely returns to the siblings it skipped. Here the deepest nodes are the hot ones."

**Understand:**
- **It's not DFS.** DFS always goes to the most recent child. Best-first is a global priority queue, so after a dead end it can jump back up anywhere. Those jumps are the 2–13% reuse.
- **Why so little reuse:** with 8 problems sharing a 2–16 GB pool, skipped siblings, finished answers and other problems' trees get evicted, and most are never popped again.
- **Our runs:** 3 children per expansion, ≤ 128 expansions; Llama-3.2-3B, Llama-3.1-8B, gemma-4-E4B; 40 problems.

---

## 8. "MCTS: re-descend from the root on every iteration" (CORE, ~60 s)

**Say:**
"Monte Carlo tree search is the one we spend the most time on. Every iteration has four phases:
1. **Select:** start at the root and follow the child with the best UCT score, which is its value plus an exploration bonus.
2. **Expand:** generate 3 children of the leaf you reach.
3. **Evaluate:** the PRM scores each child.
4. **Back up:** update the visit counts and mean value along the path. Then repeat."

"Orange: step 1 divisors, PRM 0.62; step 2 '1 + 2 + 4 + 71 + 142 = 220', PRM 0.94."

"For the cache: 34 to 37% of evicted KV comes back. Every iteration walks through the shallow levels, so they stay hot. Deep nodes, past the median depth of 6, go cold. That's what makes MCTS interesting: some KV is worth keeping and some isn't, and the depth tells you a lot about which."

**Understand:**
- **Picture:** node size and number = visit count N. The dark line is this iteration's path; dashed lines are the new children.
- **UCT** (upper confidence bound for trees) = Q + c · √(ln N_parent / (N_child + 1)).
  - Q is the mean backed-up PRM value: exploitation.
  - The square-root term grows for rarely visited children: exploration.
  - c = 1.0 balances the two.
- **Why the root levels stay hot:** every iteration starts at the root. Level 1 is touched every time and level 2 often, so their KV is reused constantly.
- **Our runs:** 3 children, c = 1.0, ≤ 128 expansions; four models (Llama-3.2-3B, Llama-3.1-8B, gemma-4-E4B, gemma-4-12B); 40 problems each.

**If asked:**
- **"Why these parameters?"** They're standard defaults (rStar-Math style), sized to fit our GPU time on the Spark. They weren't tuned for the cache, on purpose, so the traffic is realistic.

---

## 9. "Graph of Thoughts: branches can also merge" (SHORT, ~40 s)

**Say:**
"Graph of Thoughts adds one thing: branches can merge. Generate k thoughts, score and prune the weak ones, then aggregate several thoughts into one new node, and refine it. So the tree becomes a graph. The orange example is illustrative: sort 32 numbers by sorting sublists, then merging them into one sorted list."

"In a static GoT script, only 40.5% of KV tokens are ever read again. 59.5% are written once and never reused. The script branches k ways at every step, even when the model is sure, so the graphs are shallow, 5 to 6 hops, but wide."

"Merging adds a second way back to a node: it's needed again when it's aggregated, not only when it's extended."

**Understand:**
- **Footer caveat:** in a merge prompt, the branches' text is pasted after a new instruction. So prefix caching usually only reuses the shared start; the merged text gets re-read.
- **This slide is Vyshnavi's part.** The task is Sort-32, from her static GoT runs. Her RL work is slides 22–23.

---

## 10. "In pruning searches, most KV is soon dead" (CORE, ~45 s)

**Say:**
"Put the methods together and the pattern is clear: most branch KV dies young.
- In beam, 74 to 78% of generated tokens belong to candidates pruned at the very next step, a median 1.6 to 3.4 seconds after they were written.
- In MCTS, 63 to 66% of evicted KV is never requested again: abandoned branches and finished answers.
- In best-first it's 87 to 98%."

"Now, what do engines do when they have an SSD tier? Write on evict: every evicted block goes to the SSD. That means they're mostly writing dead data. With gemma-4-12B beam search, that's 332 to 408 GB written per 92 problems, and 80 to 98% of it is already dead when it's written."

**Understand:**
- **MCTS 63–66% and best-first 87–98%** are just the complements of the reuse numbers on slides 7–8 (34–37% and 2–13%).
- **Beam numbers** are measured from the beam traces of Llama-3.2-3B, gemma-4-E4B and gemma-4-12B on MATH-500.
- **MCTS/best-first numbers** come from the shared-pool LRU replay.
- **GB** = tokens × bytes per token from the model config.
- **"Dead when written":** at the moment LRU writes the block, its branch has already been pruned or finished. That write can never pay off.
- **"Write-on-evict, as engine SSD tiers do when enabled":** vLLM's KV offloading, LMCache and SGLang HiCache all spill evicted KV to a lower tier when configured.

---

## 11. "So every evicted node needs a fate: keep, write or drop" (CORE, ~45 s)

**Say:**
"So here's the problem. When the GPU pool is full, every evicted node needs a fate, and each option costs something different:
- **Keep** it in fast memory: costs scarce HBM or DRAM.
- **Write** it to SSD: costs flash endurance, because NAND survives a limited number of program/erase cycles.
- **Drop** it: costs GPU time, but only if the node is ever revisited."

"Our goal: decide keep, write or drop for every node, so SSD writes are minimal and recompute stays small, using only what the serving engine can see."

"Today's default, LRU plus write every evicted node, makes gemma-4-12B MCTS write 548 GB per 40 problems. That's about 1.2 years of life for a 4 TB drive."

**Understand: the 1.2-year arithmetic**
- 548.2 GB / 40 problems = 13.7 GB per problem.
- × 1,000 problems/day = 13.7 TB/day, which is 3.4 drive-writes per day on 4 TB.
- Drive budget = 4 TB × 1,500 P/E cycles = 6,000 TB.
- 6,000 TB / (13.7 TB/day × 365) ≈ 1.2 years.

The assumptions are on the footnote: 1,500 P/E cycles (typical TLC), 1,000 problems/day, write amplification 1. The writes are simulated on measured traces.

**"Only what the engine can see"** means no hints from the search framework: no UCT values, no PRM scores. That makes it deployable in vLLM/SGLang without changing every search library.

**If asked:**
- **"Why WAF 1?"** It's optimistic. Real WAF is higher, which makes things worse and makes saving writes more valuable. The slide 19 footer notes that WAF 3 divides life by 3.
- **"Is 1,000 problems a day realistic?"** It's an assumed load for one server. Life scales inversely with it, and the relative improvement doesn't change.

---

## 12. "Prior work is either tree-aware or flash-aware, not both" (SHORT, ~40 s)

**Say:**
"Existing work splits in two. Tree-aware systems ignore flash wear, and flash-aware systems ignore the tree."

**Walk the table:**
- **SGLang RadixAttention:** a prefix tree for KV reuse, with LRU eviction. Tree-aware, no wear.
- **KVFlow (arXiv 2507.07400):** workflow-aware eviction and prefetch for agents. Uses the agent graph, no wear.
- **ArborKV (arXiv 2605.22106):** search-aware, but lossy token eviction inside the GPU only. No SSD.
- **Write-aware flash KV** (arXiv 2609.07175, TAMER, Mayfly, HBFWeave): cut flash writes for offloaded KV, but treat KV as a flat stream, with no tree.
- **LifeKV (IISWC '26) and MQSim 2.0:** lifetime-aware placement on FDP SSDs. Flash-aware, not tree-aware.
- **Parrot:** imitates the optimal eviction policy, for CPU caches. It's the inspiration for our training method, not a KV system.
- **This work:** keep/write/drop per tree node, with engine-only gates. Both columns are "yes".

**Say:**
"Our arXiv search found no prior work that uses search-tree structure to minimize flash writes."

**If asked (these aren't on the slide, so know them):**
- **Gandalf, Lachesis, SARIA** are the closest KV-offload/endurance papers.
- **SARIA's** headline saving holds at low load only.
- **Lachesis** already argues for SSD KV for agents.
- None of them decide per tree node.
- Phrase it carefully: "we found none", not "none exist".

---

## 13. "RL failed here; imitating the optimal worked" (CORE, ~60 s)

**Say:**
"Our first idea was reinforcement learning:
- **State:** what the engine sees about the evicted node: size, hits, idle time, children, depth.
- **Action:** drop, keep in memory, or write to SSD.
- **Reward:** minus GB written, minus μ times restore time. We raised μ until restore time was at most 0.2% of GPU time."

**Walk the table:**
- **Write every evicted node:** 47.1 GB, meets the budget. It's the baseline.
- **Optimal, which knows the future:** 14.5 GB, and less restore time too. That's the target.
- **PPO, GRPO, and online experts (Cacheus):** 0 GB written. They collapsed to 'drop everything' and blew the restore budget, about 0.4%, twice the limit.
- **DQN** writes 23.2 GB but just misses, at 0.202%.
- **Tabular Q-learning (RLCache) and a contextual bandit** also miss.
- **The only learned policy that meets the budget is imitation of the optimal (Parrot):** 21.8 GB at 0.164%, less than half of write-everything.

"Why did RL fail? Whether a node comes back is only known minutes after the decision. That's a sparse, late reward, and the agent can't tell which decision caused it, so it learns the safe-looking 'never write'. So our gates learn by imitating the optimal decision instead."

**Understand:**
- **μ is a Lagrange multiplier:** a price on restore time, raised until the constraint holds (≤ 0.2% of GPU time).
- **"Restore time"** = time to bring back evicted KV that is needed again, by recompute or SSD reload.
- **Setup:** Llama-3.2-3B MCTS, 1 GB memory buffer, 10 test problems.
  - Recompute 18.2 µs/token was **measured**.
  - SSD reload at 25 GB/s was **assumed**. That's a fast path, chosen so that writing can actually pay off; with a slow SSD, the answer would just be 'drop'.
- **Imitation works because we can compute the optimal answer offline** from recorded traces: we know the future in the replay. The gate learns to predict that answer from present-time features. At serving time it uses only current features, never the future.

**If asked:**
- **"Did you tune the RL enough?"** We tried six families: PPO, GRPO, DQN, tabular Q, online experts, bandit. They fail the same way, and the cause is structural (delayed, sparse reward), not a hyperparameter.

---

## 14. "What comes back depends, first, on the search shape" (CORE, ~45 s)

**Say:**
"Here's the first observation, all methods in one table. The share of evicted KV that is used again:
- best-first: 2–13%, depth 14–17;
- MCTS: 34–37%, depth 6;
- beam: about 100% for survivors, depth 15–18;
- step-wise best-of-N: about 100%, depth 20–28;
- Graph of Thoughts: 40.5% with the static script and 68–79% when RL steers it, depth 5–6."

"So no fixed rule works:
- **Write everything** wastes endurance on MCTS and best-first, where most written bytes are never read.
- **Drop everything** pays heavy recompute on beam and best-of-N, where almost everything comes back."

**Understand:**
- **Footer:** the share of evicted live KV requested again, under an LRU shared pool of 2–16 GB, simulated on measured traces.
- **The GoT row is a different measurement:** share of KV blocks read again in Vyshnavi's GoT pilot, not our shared-pool LRU replay. If someone compares rows directly, say so.
- **How RL-steered GoT gets more reuse:** it makes less dead KV. It branches only at uncertainty spikes and pays a cost for every KV token. The numerator stays; the denominator shrinks (slides 22–23).

---

## 15. "Within a search, depth decides: levels act like MoE layers" (CORE, ~60 s)

**Say:**
"Second observation, inside one search. An MCTS tree behaves like a mixture-of-experts model turned sideways:
- each tree level is a layer;
- each node is an expert;
- each request's path from the root is a token being routed;
- the router is the search's selection rule."

"Like MoE, a few experts at each layer get almost all the traffic. In levels 1 to 3, 69 to 100% of nodes are reactivated later. From level 4 down, at most 18% are."

"And the search's own rule, UCT, predicts the next node at each level with 96 to 100% top-1 accuracy. A simple visit-frequency counter, which is what a cache would naturally use, gets only 0 to 48%."

"So depth predicts reuse, and the search's rule knows exactly what comes next. But the cache never sees that rule. It has to learn it."

**Understand:**
- **Why the analogy helps:** MoE serving already has "expert caching", meaning keep the hot experts resident. Here the hot experts are shallow nodes.
- **96–100% top-1:** replay UCT on the logged tree state and ask which child it picks next at each level. It's essentially deterministic given N and Q.
- **0–48% for frequency:** "most visited so far" isn't what UCT picks next. The exploration bonus deliberately favours less-visited children.
- **Footnote:** measured on our MCTS traces. Best-first is the opposite: the deepest nodes are hot.

**If asked:**
- **"Why not just give the cache the UCT values?"** We tested it: adding the search's own scores (N, Q, value) helps only 2–9% (slide 24). Staying engine-only costs little and needs no changes to search frameworks.

---

## 16. "Our approach: two learned gates pick keep, write or drop" (CORE, ~60 s)

**Say:**
"Our approach is two small learned gates in the engine.

The input is per-node signals the engine's prefix tree already has: hits, idle time, age, child and sibling activity, and depth.

1. **Keep gate:** estimates the probability this node is reused within the next 8 requests of its tree. When memory is full, we evict the lowest first, so hot nodes stay in fast memory and are never written.
2. **Write gate:** runs on whatever gets evicted. It estimates the probability the node is ever reused before the search ends. If that's at least θ = 0.2, write it to SSD, because it's cold but likely to come back. Otherwise, drop it and recompute if it's ever revisited."

"Both gates are gradient-boosted trees trained to imitate the optimal decision on recorded traces. They're trained on Llama-3.2-3B runs and tested on other models and shapes, with θ = 0.2 throughout."

**Understand:**
- **Model:** scikit-learn HistGradientBoostingClassifier (200 iterations, learning rate 0.08, 31 leaves).
- **15 features:** depth, context tokens, tokens, hits, idle, age, number of children, children hit, number of siblings, siblings hit, parent idle, tree iteration, tree nodes, window overlap, window new.
  - None of them is N, Q or the PRM value.
- **Labels:** from the recorded future (did this node come back within 8 requests / ever?). Belady supervision.
- **At inference:** only current features. No future information.
- **Online variant:** it can refit every 40 ticks on labels that have matured.
- **Why θ = 0.2:** write only if there's at least a 1-in-5 chance it comes back. It's one operating point, fixed across all runs, not tuned per run.
  - Raise θ: fewer writes, more recompute.
  - Lower θ: the reverse.
- **Why trees, not a neural net:** tiny, fast at eviction time (microseconds), interpretable, and they work well on tabular features.

---

## 17. "We ran real searches and replayed the cache offline" (SHORT, ~40 s)

**Say:**
"How we measured. On the DGX Spark we ran real searches:
- a search client for MCTS, best-first, beam, best-of-N and DFS, continuing every node by exact token ids;
- a vLLM 0.32 policy server with prefix caching on;
- a separate PRM server."

"We logged everything: node token ids, parents, events, and vLLM's cache counters. Then on the laptop we replayed the cache:
- **Block census:** hash every node into 16-token blocks, the way vLLM does. Our replay matches vLLM's own cached-token counts within 5%.
- **Shared-pool simulator:** all trees run concurrently against one 2 to 16 GB fast-memory pool.
- **Policies compared:** LRU, per-level top-k, a search-router hint, our learned gates, and Belady optimal. We count SSD bytes written and read, and KV recomputed."

"The key point: the requests are real and only the cache is simulated, so every policy sees identical traffic."

**Understand:**
- **Models:** Llama-3.2-3B, Llama-3.1-8B, gemma-4-E4B, gemma-4-12B, plus one R1-Distill run. PRM: RLHFlow Llama3.1-8B. MATH-500 level 5, 30–40 problems per run, ≤ 128 expansions. 18 runs total.
- **Why simulate instead of running inside vLLM:** a fair comparison (same traffic for every policy) and the Belady optimal is only possible offline. Putting it inside the engine is future work (slide 27).
- **Exact token-id continuation:** we send token ids, not text, so children share their parent's prefix exactly and prefix caching really hits.

---

## 18. "A learned keep gate gets close to optimal" (CORE, ~45 s)

**Say:**
"First result: the keep gate alone. In this mode evicted nodes are dropped, so there are 0 SSD writes; we only measure how much KV gets recomputed. Lower is better. Three bars per model: LRU, our gate, and Belady optimal."

**Walk it (GB recomputed per run):**

| Model, pool | LRU | Gate | Optimal | Note |
|---|---|---|---|---|
| Llama-3.2-3B, 4 GB | 48.3 | 18.7 | 7.7 | the training model |
| Llama-3.1-8B, 4 GB | 74.1 | 31.7 | 20.0 | |
| gemma-4-E4B, 2 GB | 8.9 | 1.6 | 0 | |
| gemma-4-12B, 16 GB | 350.5 | 160.9 | 100.0 | |

"On the three models the gate never saw, it closes 76 to 94% of the gap between LRU and optimal, across pool sizes from 2 to 16 GB. It cuts recompute 2 to 6× versus LRU. And it matches a predictor that replays the search's own selection rule, without asking the search anything."

**Understand:**
- **Gap closed** = (LRU − gate) / (LRU − optimal).
  - 8B: (74.1 − 31.7)/(74.1 − 20.0) = 78%.
  - E4B: 7.3/8.9 = 82%.
  - 12B: 189.6/250.5 = 76%.
  - The 94% top of the range comes from other pool sizes.
- **2–6×:** 74.1/31.7 ≈ 2.3; 8.9/1.6 ≈ 5.6; 350.5/160.9 ≈ 2.2.
- **Bars** are scaled per model to that model's LRU, so compare the shapes, not the lengths across rows.

---

## 19. "SSD writes fall by two-thirds or more" (CORE, ~60 s)

**Say:**
"Now the full three-tier policy, with the keep gate and the write gate together. This is the number for an SSD vendor: GB written to the SSD per run, write-every-evicted LRU vs our three tiers."

**Walk the table (write-all → three tiers):**
- Llama-3.2-3B MCTS: 76.0 → 25.3 GB (−67%).
- Llama-3.1-8B MCTS: 112.1 → 38.0 (−66%).
- gemma-4-E4B MCTS: 21.1 → 1.1 (−95%).
- gemma-4-12B MCTS: 548.2 → 181.5 (−67%).
- Llama-3.1-8B best-first: 57.9 → 5.6 (−90%).
- Llama-3.1-8B beam: 8.1 → 2.4 (−70%).
- GoT static DAG: 34.2 → 8.9 (−74%).
- GoT RL-steered: 14.8 → 2.6 (−82%).

"The last column is the price: KV still recomputed, for example 26 GB for gemma-12B. That's GPU time we trade for endurance."

"On the right is drive life. Using the formula shown, gemma-4-12B MCTS goes from 1.2 to 3.6 years on a 4 TB drive, which is 3.4 down to 1.1 drive-writes per day. Llama-3.2-3B goes from 9 to 26 years."

**Understand: the formula**
- life (years) = budget ÷ (NAND TB/day × 365).
- budget = 4 TB × 1,500 P/E = 6,000 TB.
- NAND TB/day = host TB/day × WAF.
- host TB/day = GB per problem × problems per day ÷ 1,000.

**Understand: the two worked numbers**
- **gemma-12B:** 181.5/40 = 4.54 GB per problem → 4.54 TB/day → 6,000/(4.54 × 365) = 3.6 years.
- **Llama-3B:** 76.0/40 = 1.9 GB per problem → 1.9 TB/day → 8.7 years ≈ 9. After the gate: 25.3/40 = 0.63 → 26 years.

**Understand: footer**
- Runs of 40 problems (beam 30), θ = 0.2. The beam run was added to training (see slide 24).
- Assumes 1,000 problems/day and WAF 1. The workbook's pessimistic WAF 3 divides life by 3.
- NAND writes were not measured on a real drive. That's honest and important for Micron: these are host writes from simulation.

**Before presenting:** confirm where the two GoT rows came from (model, pool, number of problems). They aren't in our replay outputs. The footer says "Runs of 40 problems", and the GoT pilot used 6 test problems.

**If asked:**
- **"Is the recompute worth it?"** The gate also beats LRU on recompute (slide 18). Overall it trades a small amount of GPU time for 3× drive life.

---

## 20. "Remaining writes sit in a mid-depth band" (SHORT, ~45 s)

**Say:**
"Where do the remaining writes come from? Here's Llama-3.1-8B MCTS at 4 GB, by tree level. Colours show what the policy did: served from fast memory, written to SSD, or dropped. The right column is how much evicted KV at that level actually returns."

**Per level:**
- L1: nothing evicted. The root level is always in use.
- L2: 35% returns.
- L3: 63%.
- L4: 56%.
- L5: 11%.
- L6 and deeper: about 1%.

"So the writes concentrate in a thin middle band, levels 3 and 4. Deep nodes are dead ends: MCTS solutions end at depth 5 to 6, so deeper KV is finished answers and branches UCT never picks again. If we wrote all of L5 and below, we'd add 69 GB of SSD writes to save only 4.8 GB of recompute."

"But depth is an outcome, not a rule. In best-first, the deepest nodes are the hot ones: 162 GB are served from fast memory at depth 8 or more. That's why we learn the gate instead of hard-coding 'keep shallow'."

**Understand:** this is the picture on the cover slide, now with data. The same pattern holds on Llama-3.2-3B and gemma-4-12B.

---

## 21. "Other search shapes need other levers" (SHORT, ~50 s)

**Say:**
"For other shapes, the best lever isn't the gate."

**Left: beam on gemma-4-12B (accuracy 0.91).**

| GPU pool | Write on evict | Dead when written | Drop pruned instead |
|---|---|---|---|
| 1 GiB | 408 GB | 80% | 80 GB (5×) |
| 2 GiB | 369 GB | 89% | 42 GB (9×) |
| 4 GiB | 332 GB | 98% | 6.8 GB (49×) |

"If the engine simply drops a branch when the search prunes it, writes fall to 80, 42 and 6.8 GB: 5 to 49 times fewer. One rule, no learning needed."

**Right: early stopping with DeepConf on R1-Distill-8B, AIME-2025, 32 traces.** DeepConf stops traces whose confidence drops.

| | No stop | Keep 90% | Keep 10% |
|---|---|---|---|
| Tokens | 2.86 M | 2.49 M | 1.63 M |
| Vote accuracy | 8/10 | 8/10 | 8/10 |
| Peak KV use (32 GiB) | ≈ 100% | 100% | 67% |
| Overflow from stopped traces | – | 2.5% | 3.7% |

"Keeping only the most confident 10% cuts tokens from 2.86 to 1.63 million, 43% less, with the same 8 of 10 accuracy. Peak KV use drops to 67% of the 32 GiB pool. Stopped traces stop early, at a median of 1.3 to 1.7 thousand tokens, so almost all overflow belongs to survivors. Early stopping shrinks KV before it exists."

**Understand:**
- **"Keep 90% / 10%"** is DeepConf's threshold: the confidence cut-off is set so the top 90% or 10% of traces (by a warm-up's confidence) continue.
- **Beam numbers:** 92 MATH-500 problems, 16 candidates per step (4 kept × 4 children). GB from config bytes per token.

---

## 22. "Steer the search, and less KV is made" (SHORT, ~45 s; Vyshnavi's slide)

**Say:**
"Everything so far leaves the search alone and manages its KV. The other side is to steer the search itself, so less KV is made. This is Graph of Thoughts with a reinforcement-learning policy."

"The policy observes three things:
- the generator's token entropy H_t, which measures how unsure the model is;
- the PRM's step score;
- the share of the KV budget already used."

"A small policy, under 2 MB, chooses the next action: continue in a line, branch three ways, aggregate, backtrack, prune, or stop. It's trained with a cost limit: a multiplier λ rises whenever KV plus latency cost goes over the budget of 1.20, so expensive graphs are penalised."

**The three cards:**
1. **Branch only when unsure:** branching fires at uncertainty spikes (entropy ≥ 1.8 nats), not every step.
2. **No empty exits:** stop and prune are masked before the first step, so the policy can't quit having done nothing.
3. **Four trainers:** GRPO, PPO-Lagrangian, RLOO-Lagrangian and DAPO-Lagrangian; 12 training problems × 4 rollouts each.

"Unlike the cache gate, this RL picks the next search step, gets its reward at the answer a few steps later, and pays for every KV token it makes."

**Understand: why RL works here but failed on slide 13**
- Here the reward comes within a few steps, and the cost is dense (every token).
- In the cache problem, the reward came minutes later and was sparse.

---

## 23. "Under a cost limit, most KV made is used" (SHORT, ~45 s)

**Say:**
"Pilot results on 6 held-out problems. Columns: solved, KV-plus-latency cost against the 1.20 budget, share of KV blocks read again, and depth."

**Rows:**
- **Static GoT:** cost about 2.9, way over budget, 40% reuse.
- **GRPO:** cheap at 0.39, but only because it collapsed into stopping after 2 steps. It solved 0 of 6, with 18% reuse.
- **PPO-Lag:** 1/6, cost 0.61, 68% reuse.
- **DAPO-Lag:** 1/6, cost 0.51, 74%. It cut its cost from 2.96 to 0.50 during training.
- **RLOO-Lag:** best. 2/6, cost 1.05 (inside the budget), 79% reuse, depth 5.5. It kept λ active at 0.18 and branched and merged the most.

"The working policies stay under budget and reuse 68 to 79% of their KV, against 40% for static GoT. Accuracy differs by only one or two problems of six, so this is a pilot."

**Understand:**
- **Why reuse goes up:** the RL makes fewer dead branches. It branches only when unsure, and pays for every token. Aggregate and backtrack reuse KV that already exists.
- **Static GoT's cost** was read from the Pareto plot. Its 9.0% accuracy is on Sort-32, a different task, so it isn't compared in the "solved" column.
- **The slide says "40%"** and slides 9/14 say "40.5%". Same number; say it one way.

---

## 24. "Where the policy struggled, and the fixes" (SHORT, ~45 s)

**Say:**
"Three places the policy struggled, and what fixed each one."

1. **Beam:** the gate had never seen a beam search. Adding one gemma beam run to training cut recompute on Llama-3.1-8B from 12.0 to 3.6 GB, and three-tier SSD writes from 7.8 to 2.4 GB.
2. **Best-of-N:** all active chains overflow the pool, so no keep policy can help. The fix is scheduling, not caching. With capacity-aware gang ordering, we run chains in groups that fit the pool. SSD writes fall 70 to 89%. The cost is a 6 to 12× longer schedule; throughput isn't measured yet.
3. **Depth:** our MCTS trees are shallow, 5 to 6 levels, while other shapes reach depth 40. Removing depth features changes MCTS results by under 10%, because the trees are shallow. A gate trained only on shallow trees fails on deep ones, so cover every search shape in training.

"Two more findings. Ranking nodes within their level adds nothing. And giving the gate the search's own scores, visits, value and PRM, adds only 2 to 9%. So staying framework-agnostic costs little."

"Each failure was missing training data, not a broken idea: train on every search shape you serve."

---

## 25. Statement: "Most evicted tree-search KV should never reach flash." (CORE, ~15 s)

**Say:**
"So our one-sentence claim: most evicted tree-search KV should never reach flash. An engine-side learned gate keeps the hot nodes, writes a thin mid-depth band and drops the rest. That gives 66 to 95% fewer SSD writes on MCTS and best-first, with no hints from the search framework."

Pause here; let it land.

---

## 26. "What we found, and what it means for SSD design" (CORE, ~45 s)

**Say:**
"What we found:
1. Branching raises accuracy, from 48% for one trace to 80% for the vote, but multiplies live KV, and most of it dies young.
2. Whether evicted KV returns depends on the search shape: about 100% for beam survivors and best-of-N, 34–37% for MCTS, 2–13% for best-first.
3. In MCTS, tree levels behave like MoE layers: shallow levels hot, a mid-depth band warm, deep levels dead.
4. RL agents for write-or-drop were unstable, and imitating the optimal decision works. RL that steers the search under a KV budget looks promising, as a pilot."

"Design rules for anyone building an SSD tier for LLM serving:
1. Never write a branch the search has already killed: drop at prune or abort. For beam that's 5 to 49× fewer writes.
2. Keep hot nodes in fast memory, write only the band likely to return, and drop the rest. That's 66 to 95% fewer SSD writes, and drive life goes from 1.2 to 3.6 years for gemma-4-12B MCTS.
3. An engine-only learned gate gets 76 to 94% of the way to optimal keeping on unseen models, with no hints from the search.
4. Train the gate on every search shape you serve."

**Footer:**
- "Measured traces, simulated cache." Say this plainly.
- Side result: an FP8 KV cache showed no detectable accuracy change over 40 problems. That halves KV bytes, which helps everything above.

---

## 27. "Into a real engine, bigger models, more architectures" (SHORT, ~45 s)

**Say:**
"Four next steps.

1. **Inside vLLM and SGLang:** run the two gates at eviction in vLLM's KV offloading path and SGLang's hierarchical radix cache, HiCache. Add a 'branch closed' hint from the search so dead KV is dropped immediately. Then measure throughput, real NAND writes and write amplification on an actual drive.
2. **Where KV lands inside the SSD:**
   - group written KV by predicted lifetime using FDP placement handles;
   - add a 'short-lived, keep in SLC' hint, and TRIM when a branch dies;
   - compare a UCB bandit, cost-limited RL with garbage-collection copies as the delayed cost, and imitation of an oracle placement;
   - validate on FEMU with FDP and on a real FDP drive's media-write counters.
3. **Models that barely fit:** when weights fill memory, little room is left for KV and the SSD tier runs constantly. For gemma-4-12B, 4 GiB of KV holds only 12.8 thousand tokens, and 1 GiB holds 3.2 thousand, fewer than 16 candidates × 512-token steps. Next: 70B-class models on the 128 GB Spark, and 12B on the 24 GB RTX 3090.
4. **A spectrum of architectures:** KV per token already varies 15× in our runs, from 22 KB for gemma-4-E4B to 336 KB for gemma-4-12B, and that moves the write-or-recompute balance. Next: compressed-KV attention (DeepSeek-V2-Lite with MLA), mixture-of-experts (gpt-oss-20b), sliding-window hybrids, and state-space hybrids (Nemotron-H)."

"Also: measured recompute time for the 8B and 12B models, deeper MCTS, and tasks beyond math, such as code and agents."

Close with: "Thank you, happy to take questions."

**Understand:**
- **FDP:** Flexible Data Placement, an NVMe feature that lets the host tag writes so data with similar lifetime lands in the same erase unit. Then garbage collection copies less, which lowers WAF.
- **SLC hint:** short-lived data kept in the faster single-level-cell cache, so it never wears the TLC/QLC area.
- **TRIM:** tells the drive a block is dead, so GC doesn't copy it.
- **Why these matter for Micron:** our gates decide *whether* to write. FDP/SLC/TRIM decide *where* it lands. Together they attack both host writes and WAF.

---

## Cross-cutting questions to be ready for

- **"Is anything measured on a real SSD?"** No. Host writes come from simulation on real request traces. NAND writes and WAF are not measured, and that's the first item in future work.
- **"Why not just make the search cache-friendly?"** That's Vyshnavi's GoT + RL part, and it trades accuracy for memory. Our gate is the other side: it leaves the search untouched.
- **"How does the gate know the future?"** It doesn't. It's trained on labels computed from recorded futures, but at serving time it only sees current engine signals.
- **"Why is a node selected the way it is?"** Each search uses its standard published rule (UCT, PRM beam, best-first, best-of-N vote), untuned for the cache, so the traffic is realistic. The rule decides what comes back, and the gate learns that without being told.
- **"How general is this?"** Four models, five search shapes, pools from 1 to 16 GB, MATH-500 level 5. Not yet code or agents. Deep trees need training coverage.
