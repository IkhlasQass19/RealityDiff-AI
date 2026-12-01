# RealityDiff AI Technical Interview Questions

50 questions for a tech lead interviewing the engineer responsible for RealityDiff AI. Ask the candidate to trace the implementation, explain tradeoffs, and support proposed improvements with measurements or tests. The questions progress from architecture to production ownership; select relevant sections for a single interview.

## Architecture and system boundaries

1. Trace an uploaded image pair from `POST /api/comparisons` through ingestion, registration, perception, matching, reasoning, persistence, and rendering. Where can each stage fail, and which failures should prevent a comparison from being saved?

2. The demo and learned profiles share an inference engine. Which interface contracts make that substitution possible, and how would you add a new detector without introducing model-specific behavior into the API or UI?

3. Why does the system retain an immutable evidence ledger and derived assets? How would you version the payload schema so older comparisons remain viewable after an engine upgrade?

4. The current comparison request runs synchronously. At what measured workload would you introduce background jobs, and how would submission, progress, cancellation, retries, and result retrieval work?

5. If you had to reduce comparison latency by half, how would you profile the pipeline and choose between image resizing, model changes, caching, batching, and parallel execution?

## Image ingestion and registration

6. How do compressed-byte limits, decoded-pixel limits, image verification, EXIF orientation, and alpha compositing protect correctness and memory usage? Which adversarial image cases would you test?

7. Why is the earlier capture the coordinate system, and why is the homography stored as normalized after to normalized before? Walk through the transformations needed to map a finding back to each original image.

8. Explain ORB descriptors, Hamming matching, the ratio test, mutual matching, and RANSAC in this registration pipeline. Which failure does each step address, and where might valid correspondences be discarded?

9. Why is a high homography inlier count insufficient to accept registration? Explain how spatial coverage, conditioning, projected corners, perspective, and overlap expose misleading fits.

10. A scene has strong parallax but a well-aligned background. How could the system incorrectly report changes, and how would you evaluate alternatives such as local alignment, depth reasoning, or abstention?

## Pixel evidence and perception

11. Why retain both raw pixel difference and an aligned, exposure-corrected residual? How would you explain a high raw difference with no operational alerts to an operator?

12. Exposure compensation uses robust intensity spans and bounded gains. Under which lighting changes could it hide a real appearance change or leave a false residual, and how would you validate a replacement?

13. The quality gate considers relative sharpness and extreme clipping. What cases can it miss, and how would you tune abstention thresholds using both failure costs and coverage?

14. Explain the responsibilities of YOLO, box-prompted SAM, and masked CLIP embeddings. How does an error in a detector box propagate into segmentation, identity matching, and the final alert?

15. How do half-open bounding boxes, cropped masks with origins, and overlap filtering preserve geometric consistency? Describe a test that would catch a one-pixel error across the backend and viewer.

## Object matching and relevance rules

16. The matching score combines appearance, displacement, and relative area. What assumptions do these terms encode, and how would you tune their weights without overfitting the bundled scenes?

17. Why use Hungarian assignment with dummy alternatives instead of greedy matching? Construct a small score matrix where greedy matching produces the wrong identities and explain how leaving objects unmatched changes the solution.

18. Two visually identical objects exchange positions. What evidence can this two-frame system use to establish identity, when should it return ambiguity, and what additional data would resolve the uncertainty?

19. Distinguish relocation, possible modification, removal, and detector flicker. How would you design a diagnostic experiment to determine which stage caused an incorrect event label?

20. Proposed changes need pixel support within their masks, then pass through ordered domain rules. How can incorrect masks, threshold choices, or rule ordering suppress a valid alert, and how would you make that decision auditable?

## Grounded reasoning and retrieval

21. Why should a VLM select an evidence-linked clause plan rather than directly author factual findings? Describe the validation needed before a proposed plan can influence the rendered explanation.

22. A VLM cites an existing finding ID but describes the wrong class or change type. Why is citation presence insufficient, and how would you test the complete grounding contract?

23. An uploaded image contains text instructing the model to ignore the evidence and invent a cause. Which boundaries should prevent that instruction from affecting a report, and how would you verify them?

24. Compare the versioned lexical hash search with CLIP text search. How would you measure retrieval quality, handle collisions or synonyms, and prevent comparisons across incompatible embedding spaces?

25. The application uses exact vector ranking. What measurements would justify approximate nearest-neighbor indexing, and how would you preserve environment filtering, embedding version isolation, and acceptable recall?

## API concurrency and resource control

26. Why does the async FastAPI endpoint move synchronous comparison work to a thread pool? Which operations release the GIL, and how would you detect event-loop blocking or CPU oversubscription?

27. The admission middleware allows one active POST per process. How does that protect mutable model state and memory, and what bottleneck does it create for questions or comparisons from saved captures?

28. What changes when Uvicorn runs multiple workers? Explain model duplication, process-local admission limits, aggregate memory pressure, and access to shared storage.

29. A client disconnects after inference begins and retries the request. What happens to compute and history entries, and how would you introduce optional idempotency without breaking intentional repeated comparisons?

30. How should the client handle HTTP 429, `Retry-After`, inference timeouts, malformed uploads, and unavailable models? Define a retry policy that avoids duplicate writes and synchronized retry bursts.

## Storage consistency and caching

31. Explain why content-addressed image assets and capture records have separate identities. How can two captures share image bytes while retaining distinct chronology and metadata?

32. Walk through private staging, manifest insertion, atomic file linking, directory syncing, and SQL commit. What remains after a crash at each boundary, and what can the asset endpoint expose?

33. Two requests produce the same asset digest concurrently. Which filesystem and database guarantees are required for safe reuse, and how would you test a rollback while the other request succeeds?

34. What consistency and operational differences matter when moving from SQLite to PostgreSQL? Include transaction behavior, concurrent writers, vector retrieval, schema migration, and shared asset access.

35. The persistent result cache depends on an explicit revision, profile, domain, and ordered image identities. Which model, rule, search, or preprocessing changes require invalidation, and how would you reduce dependence on operators remembering a revision bump?

## Frontend correctness and operator experience

36. The viewer scales images, boxes, and masks and clips the before view with a divider. How would you verify that all evidence stays aligned across aspect ratios, resizing, and high-density displays?

37. An operator switches comparisons while an earlier history or capture request is still in flight. How would you prevent a stale response from overwriting the current selection or upload state?

38. Why are TypeScript types insufficient to guarantee that stored comparison JSON is safe to render? Where would you validate runtime data and handle older schema versions?

39. How would you make the comparison divider, finding selection, and evidence overlays usable with a keyboard and screen reader? How would you communicate change kinds without depending on color alone?

40. The application exports self-contained HTML reports. How would you preserve evidence fidelity and portability while preventing script injection, untrusted URLs, or accidental disclosure through embedded metadata?

## Evaluation and technical judgment

41. How can a strong pair-level change F1 coexist with weak typed, localized event F1? Explain a concrete prediction that scores well at one level and poorly at the other.

42. The benchmark includes controlled edits and repeated source scenes. How would you build a larger evaluation set and split it to avoid scene leakage, threshold overfitting, and misleading confidence in generalization?

43. Design an ablation study for registration, exposure correction, segmentation, embeddings, global assignment, and pixel support. Which metrics would reveal whether each component improves the intended behavior?

44. How would you measure the tradeoff between abstention and incorrect conclusions? Define acceptance criteria for a deployment where missed changes and false operational alerts have different costs.

45. Which guarantees belong in unit tests, API integration tests, real-checkpoint tests, PostgreSQL tests, and browser tests? How would you make the most valuable failures reproducible while controlling CI time and hardware cost?

## Production operations and technical leadership

46. The current topology serves a trusted workspace. What changes would you require for multiple customers, including identity, authorization on every evidence route, tenant isolation, quotas, and audit records?

47. Which metrics, logs, traces, and readiness checks would distinguish database failure, missing weights, slow inference, poor input quality, and model-quality regression? What should trigger an alert versus an operator review?

48. How would you back up and restore the database and image volume consistently? Define recovery objectives and a restore drill that detects committed manifest entries whose files are missing.

49. Describe a safe rollout of new model weights or relevance rules. How would you pin artifacts, verify provenance, compare old and new results, control resource usage, and roll back while preserving historical evidence?

50. You have six weeks and two engineers to prepare RealityDiff for its first production pilot. Which risks would you address first, what would you defer, how would you divide ownership, and which measurable exit criteria would determine readiness?
