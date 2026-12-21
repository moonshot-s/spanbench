SpanBench results
Ashraf Shaik, CoreWeave
ashaik@coreweave.com

Check the counts

Use Python 3.10 or later. From the repository root, run
python3 analysis/check_tables.py. In the standalone results ZIP,
run python3 check_tables.py instead. Leave assertions enabled.
The checker uses the CSV files and the standard library. It compares
counts and paired outcomes, including cases where a saved answer
ended too early to establish an exact score.

Code and documentation
https://github.com/moonshot-s/spanbench

Paths below refer to the repository root. The public files exclude
corpus text, raw model responses and model weights. For questions
about reuse, contact the author. No software license is included.

Reading the tables

A case is one task. Each source program or article can yield several cases.
The dev split is the development set. The held split uses other sources.
The CSV files use UTF-8. A blank field means that a value is missing or
does not apply. A zero is a measured value.

CC denotes Python, DC-a prose infilling and DC-b renaming. F-S assigns three
mask tokens per gap and F-T divides eight tokens across the gaps. Argument
lists can require additional space. NFE counts model forward passes. UCR is
the unintended change rate outside the marked spans. UCR ignores whitespace.
Use analysis/exact.py for a character-by-character comparison of a complete answer.

File guide

wiki_revisions.csv, code_sources.csv
  The first maps all 177 article tags to Wikipedia revision URLs and hashes
  of the exact UTF-8 passages, including the original newline convention.
  The second identifies MBPP and HumanEval downloads and SHA-256 hashes of
  the files as fetched. Dataset providers' terms apply to their materials.
  Lookup keys for the Wikipedia file are split and source. For provenance
  see spanbench/generation/corpora.py.

observations.csv
  Raw run indicators and cost fields with no input articles or code bodies.
  Join on split, id and system. Cluster on source within split. first_success
  is the first proposal, except that separate JSON calls record only per-hole
  parsing and its first_success is therefore blank. terminal_success is the
  historical verifier outcome. Rename scores here use the original count rule.
  Refusals with zero model calls are omitted. seconds, nfe and positions cover
  the whole run. Use first_seconds and first_nfe for the held-out FIM analysis.
  ar_repair is base Qwen. ar_repair_instruct is raw instruct. ar_repair_chat
  uses the chat template. ar_seq and ar_seq_chat are the separate JSON requests.
  dreamcoder uses a one-sentence neighborhood on each side for locality.
  window_targets and ar_patch_chat are the two target-only interfaces.
  dllm_revise denotes verifier-guided remasking. k counts gaps or mentions.

performance.csv, contrasts.csv, revision.csv
  Matched infilling and historical aggregate scores, paired contrasts,
  source intervals in percentage points and transitions between independent
  diffusion and revision attempts. The sensitivity_only row assumes that
  every old target success is exact. Its columns describe that hypothetical
  scenario only. They do not establish a ranking under exact scoring.
  Holm adjustment applies to the four development base JSON sign-flip tests.
  signature_fim_vs_diffusion compares first-pass plain FIM with Dream-Coder
  over 89 development signature-and-call cases, clustered by 46 source tags.
  Positive differences favor FIM. Its interval is exploratory.
  First-round costs cover the proposal within the repair run.

grid.csv, strata.csv, matched_views.csv, errors.csv
  Per-cell counts, distance strata, the overlap of identifier templates and
  test strings across views, and development error diagnostics. In errors.csv
  ar_repair and ar_repair_chat refer to their first joint proposal.

locality_rounds.csv, locality_coverage.csv, locality_nonzero.csv, patch_errors.csv
  One audit row per attempted rename round, terminal coverage, nonzero UCR
  on historical successes, and the exact terminal chat-patch failures.
  old is the original decision. exact uses the reference after the documented
  outer line-feed convention for AR rewrites. byte_exact never normalizes.
  trace=1 means every protected substring was checked by shifted offsets.
  For a capped answer both exact columns remain blank. upper=1 marks an exact
  success or an unresolved terminal row still compatible with exact success.
  prefix_conflict records an exclusion only when an answer prefix is usable.
  Counts of zero in exact_complete with complete=0 do not imply zero accuracy.

probes.csv, probe_summary.csv, propagate.csv
  The first two files test the verifier with known answers. The third
  records what happened when the editor copied the first proposed name
  into every gap without another model call.

first_name_lengths.csv
  One row per eight-gap development program in the three-token condition.
  The id joins to ar_seq in propagate.csv. Both Qwen prompts showed the
  value in hint for each gap. isolated_tokens counts the first proposed name
  from separate requests, trimmed and tokenized on its own with the published
  Qwen tokenizer, excluding JSON syntax and added special tokens. These are
  retrospective counts, not generation costs. The table omits answer text.
  See docs/tokenizers.txt for the file revision and hash.

inputs.sha256, original_source.sha256, benchmark.sha256
  The first file records hashes of the original tasks and runs. The second
  records the original Python module hashes for provenance. Those historical
  inputs are excluded from this archive. The third covers the supplied code,
  tests and documentation. To verify them from the repository root, run
  shasum -a 256 -c results/benchmark.sha256

budget_rows.csv, budget_totals.csv, budget_pairs.csv
  Under the common policy, the editor retries distinct names from the first
  answer in order. It stops at success or the attempt limit. The diffusion
  proposals come from the independent dreamcoder run. This requires no new
  model calls. The native policy uses the saved attempts from each model's
  own repair procedure. Its diffusion answers come from dllm_revise.
  Each candidate counts as one attempt even if parsing fails. The number of
  attempts does not measure model calls, test runs or elapsed time.
  first_pass is the first successful attempt index or zero if none. attempts
  includes the first candidate and stops at success, exhaustion or the cap.
  origin identifies the recorded evidence for the first candidate. If
  all names agree and the tests fail, copying one cannot fix the program.
  b1 to b4 give cumulative successes. Cell all includes all infilling for
  native and only equality cases for common. F-S8 denotes identifiers with
  eight gaps in the F-S view. Every comparison is within split and policy.
  Differences use system minus ref in percentage points. Positive and
  negative count nonzero paired directions. The k8_change rows give the
  change in the Qwen-minus-Dream-Coder gap between F-T and F-S on matched
  templates and tests. Their totals are signed gaps, not counts of passes.
  lo and hi give source bootstrap percentiles. Resampling is fragile for
  29/29. flip and holm apply only to the two exploratory end-of-budget
  shared-rule comparisons of joint Qwen base and one-pass Dream-Coder.

nested.csv
  The same 29 programs per allocation and proposal method. pair is the
  F-S ID for both views. first, ends and full require a usable first name,
  agreement at both endpoints, or all eight. four_of_15 is the number of
  four-site subsets passing among 15 possibilities with endpoints fixed.
  All eight outputs were generated together or in sequence as originally
  logged. No model was given an input with fewer holes for this analysis.

nested_inputs.csv
  A separate input design. Each of 29 development templates supplies four
  new tasks with a known four-character name and nested one-based positions.
  extent is in characters. positive and wrong_accepted record verifier
  controls, not predictions. No new raw programs are in this table.

suffix_syntax.csv
  Compile-only checks on F-S development identifiers. At each one-based
  step a legal identifier stands in for current and previous predictions.
  The rest of the template uses blanks, markers, or distinct placeholder
  names. One means that Python compilation succeeded. Tests are not run.

canvas_pairs.csv, canvas_summary.csv
  Dream-Coder identifier pairs matched on the exact template and tests
  within split and gap count. Each pair links fs_id (three slots per gap)
  and ft_id (eight slots in total). fs and ft give their success indicators.
  invalid and disagree record verifier flags, which can overlap. At eight
  gaps the equality check precedes identifier checks, so a capped list of
  error reasons still records disagreement. The example columns show the
  shared, whitespace-trimmed identifier from every site in the illustrated
  function only. The r2 and r3 columns are archived development repeats.
  In the summary, fs and ft are counts. fs_only and ft_only are exclusive
  successes. pct is the change from fs to ft in percentage points. lo and hi
  are 95% source bootstrap limits. flip is a two-sided source sign test and
  holm adjusts these seven tests together. These exploratory tests are
  separate from the Qwen JSON and shared-repair families.
