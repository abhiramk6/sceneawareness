# Research project knowledge base

Last updated: 2026-12-10

## Project

**Depth-Aware Voice-Interactive Scene Understanding on Wearable Devices** is an M.Tech project by Abhiram Kamini (160124763012), Department of Information Technology, Chaitanya Bharathi Institute of Technology, Hyderabad. The intended system takes a camera frame and a spoken or typed query, finds relevant objects and regions, attaches relative-depth cues, produces a VLM response, checks the response against available perception evidence, and returns text and speech.

The completed project delivers a laptop-camera web application with query-linked POI evidence, a VLM response path, answer checks, browser speech input, and per-query metric logging. A Jetson Nano integration now sends camera frames to the laptop server and receives synthesized answers for headphone playback. Local VLM hosting remains a future extension.

## Research question and objectives

Research question: does passing query-selected object, region, and depth evidence to a VLM improve spatial answer grounding enough to justify the added processing time?

1. Adapt perception to egocentric scenes. The completed detector study fine-tunes YOLOv8n on Ego4D-derived frames and compares pretrained and fine-tuned weights on held-out videos.
2. Pass a structured point-of-interest (POI) record to the VLM. The application carries object label, score, region, position, and relative-depth evidence through the query pipeline.
3. Deliver an interactive laptop-camera and voice interface. The project integrates camera/file input, speech input/output, the perception stack, VLM reasoning, response checks, and query logging.

## Architecture and POI handoff

Browser or Jetson camera input → FastAPI frame ingest → object detection, segmentation, and background monocular depth → query-driven POI selection → cloud VLM → evidence check and conservative fallback → text response → laptop speech synthesis → Jetson audio queue → USB headphone playback.

POI record fields: frame ID/time; object label and confidence; bounding box or mask; left/centre/right position; relative-depth summary; query match. Relative monocular depth is not calibrated distance in metres.

## Current implementation inventory

| Module | Current model/path | Status |
|---|---|---|
| Detection | YOLOv8n; egocentric fine-tuned checkpoint at `models/yolov8n_ego.pt` | One paired evaluation run; pseudo-label supervision |
| Depth | Depth Anything V2 Small | Pretrained relative depth; no local depth benchmark or fine-tuning |
| Segmentation | FastSAM-s | Pretrained POI masks; no local mask-quality benchmark or fine-tuning |
| VLM | Gemini API; endpoint selected by configuration | Integrated cloud VLM; sample response and timing recorded |
| Verification | Detection/evidence checks and conservative fallback | Integrated response path; rates are outside the recorded evaluation |
| Voice | Browser speech input; server-side macOS `say` synthesis; Jetson ALSA USB playback | Headphone sample was audible over `UC02` at 100% mixer volume; answer-audio delivery is integrated through a server queue and the Jetson system service |

Implementation source map: `smart_glasses/main.py`, `smart_glasses/perception.py`, `smart_glasses/query_pipeline.py`, `smart_glasses/state.py`, `smart_glasses/metrics.py`, and `smart_glasses/static/index.html`.

## Egocentric YOLOv8n experiment

Source script: `scripts/finetune_yolo_egocentric.py`. Run artifacts: `runs/finetune.log`, `runs/ego_yolov8n/args.yaml`, `runs/ego_yolov8n/results.csv`, `runs/ego_yolov8n/results.png`, and `docs/yolo_ego_metrics.json` (also copied under `docs/results/`).

- Data subset: `weikaih/ego4d-random-views-20k`, shard 0; 386 training frames and 91 validation frames split by `video_uid`.
- Labels: YOLOv8x predictions with confidence ≥0.35; the validation labels are pseudo-labels, not human ground truth. Total split count lists 2,068 boxes. Validation log: 91 images and 468 instances.
- Training: YOLOv8n initialized from pretrained weights; 12 epochs; 512 px; batch 8; seed 0; MPS on Apple M1; Ultralytics 8.4.188; Python 3.12.14; torch 2.14.1; 2026-10-25.
- Paired checkpoint comparison uses the same 91-frame validation set at 640 px, measured against the teacher pseudo-labels:

| Metric | Pretrained | Fine-tuned | Change |
|---|---:|---:|---:|
| Precision | 34.58% | 60.02% | +25.44 percentage points |
| Recall | 32.72% | 30.09% | −2.63 percentage points |
| mAP@0.5 | 33.78% | 33.76% | −0.02 percentage points |
| mAP@0.5:0.95 | 24.05% | 24.52% | +0.48 percentage points |

Interpretation: precision increased, recall decreased, mAP@0.5 was unchanged, and mAP@0.5:0.95 increased slightly. This is one run against teacher-generated labels and does not establish ground-truth accuracy or overall improvement. The saved experiment records document one egocentric fine-tuned detector. Keep module fine-tuning claims aligned with the checkpoint and experiment records.

The training-time validation curve in `runs/ego_yolov8n/results.csv` uses the run's 512 px procedure; the paired pretrained-versus-fine-tuned comparison is a separate 640 px evaluation. Keep those figures distinct if reporting the training curve.

## Other module metrics and evidence

- **Depth:** the application outputs relative depth. Local AbsRel, RMSE, δ1, and per-POI depth-order accuracy are not measured. The Depth Anything V2 paper reports its own benchmark results (for example, ViT-S zero-shot KITTI AbsRel 0.078, δ1 0.936, and DA-2K relative-depth accuracy 95.3%); these are literature context, not project results.
- **Segmentation:** no human mask set, mIoU, or mask AP result exists locally. Project notes record a 5–20 s segmentation-stage range in laptop CPU runs; this is not a benchmark. FastSAM paper latency and proposal metrics use a different model setup, dataset, and GPU.
- **VLM/system:** one saved UI capture displayed 19.448 s total query time. No labeled question set or matched comparison with the selected paper is part of the saved results. The base paper is Arystanbekov, Varol, and Yazici, “Edge-Based Vision-Language Assistive System for the Visually Impaired: A Quantized VLM Approach,” IEEE TNSRE (2026), DOI 10.1109/TNSRE.2026.3696447. Its values are paper-reported and must not be mixed with project results.
- **System integration:** saved checks connected the browser camera/file flow, FastAPI ingest, perception pipeline, cloud VLM, evidence check, and browser speech. The Jetson Nano uploads 640×480 frames every six seconds and runs enabled `sceneawareness-camera` and `sceneawareness-depth-monitor` services. USB headphone output was confirmed audible; query-answer playback is integrated through the server audio queue. The D455 local warning uses calibrated depth; it remains a prototype cue, not a validated mobility safety system.

## Further research evaluation

1. Freeze a video/scene-level test split and annotate human ground truth for detector classes, depth, masks, and query answers as available.
2. Repeat detector runs; report per-class AP/recall and uncertainty intervals. Keep pseudo-label agreement separate from human-label accuracy.
3. Fine-tune a second module only with task-appropriate supervision (aligned depth for depth; masks for segmentation), then evaluate on held-out scenes.
4. Run matched ablations: RGB/query only; detector evidence; depth + POI; full system with verifier. Use the same questions, VLM endpoint, and decoding settings.
5. Measure POI accuracy/IoU, spatial QA accuracy, unsupported-claim rate, false rejection, fallback rate, AbsRel/RMSE/δ1 where valid, and end-to-end/stage latency median and P90. State hardware, checkpoint, dataset, and timing boundary.
6. Profile and optimize the laptop pipeline before claiming real-time performance; then test a local VLM and Raspberry Pi separately.
7. Evaluate real speech recognition with human speakers and word error rate.

## Selected sources

- Grauman et al., “Ego4D: Around the World in 3,000 Hours of Egocentric Video,” CVPR 2022, DOI 10.1109/CVPR52688.2022.01842.
- Yang et al., “Depth Anything V2,” NeurIPS 2024, arXiv:2406.09414.
- Zhao et al., “Fast Segment Anything,” arXiv:2306.12156, 2023.
- Ultralytics, official YOLOv8 model documentation: https://docs.ultralytics.com/models/yolov8.
- The dataset subset source is `weikaih/ego4d-random-views-20k` on Hugging Face; Ego4D source frames remain subject to Ego4D terms.

## Presentation

The final presentation is `presentation/final/Depth_Aware_Scene_Understanding_Research_Final_Submission_v2.pptx`. It has 17 slides and retains the reference presentation's title sequence. The deck uses a white background with restrained navy, blue, teal, amber, and green accents, Arial, an editable architecture diagram and metrics chart, and project screenshots.

Reference title sequence: M.Tech Dissertation — Phase II; Introduction; Problem Statement; Objectives; Literature Survey; Literature Survey; Gap Analysis; Methodology – Proposed System Architecture; Methodology – Proposed System Architecture; Implementation; Results and Analysis; Comparative Analysis with Existing Methods; Sample Outputs - Processing; Sample Outputs – Final report; Conclusion and Future Scope; Publications / Paper Submission Details; References.

The deck includes the YOLO training metric curves, a held-out detector frame, and a cropped project interface screenshot. Slides 8–9 contain a layered architecture diagram: separate frame/depth and question/perception paths, POI/VLM verification flow, response schema, speech output, and metrics logging, traced to the API, perception, query, state, metrics, and configuration code. Slide 14 shows the recorded question and answer, an interaction timeline, the waiting state, and recovery behavior for stale frames, unavailable masks, and unsupported answers. Slide 10 has two clearly marked simulated terminal layouts. The input reference names `samples/sample_scene.png` (1024×1024 source; browser screenshot reports a 640×640 frame upload) and the question “What is the closest object in front of me?”. The output example transcribes saved evidence: query ID `2f39bf45ef7f`; answer: “There's a very near obstacle directly in front of you. The closest object I can detect is a very near object, which I cannot currently identify by name.” The saved query record reports `verified=true`, `used_retry=false`, `conservative_fallback=false`, 7 detections, 3 POIs, detector 100.07 ms, segmentation 6977.17 ms, Gemini 11013.01 ms, and total 19448.41 ms. Sources are `report/figures/website_answer.png` and `smart_glasses/logs/query_metrics.csv`. The terminal layout is simulated; its values are transcribed from the saved interface and metric record.

The finalizer recorded 17 slides, package integrity pass, zero layout warnings, Arial verification, and chart/table checks. The deck was visually reviewed slide by slide after rendering. The final export was checked for package integrity and layout geometry; native PowerPoint execution was not verified. Source deck builder and finalizer: `presentation/build/create_final_deck.mjs` and `presentation/build/finalize_deck.mjs`; terminal illustration generator: `presentation/build/create_terminal_examples.py`; evidence files: `presentation/evidence/`.

The deliverable is the verified local PowerPoint file. A separate Google Slides copy was not created.


## Phase 2 review report

`documents/abhi-Lit-Survey-Report-Phase2.docx` and its PDF copy preserve the Phase 1 report content and add a 13-page implementation section on pages 25–37. The 42-page report includes a contents page plus separate lists of tables and figures, each with aligned page numbers and project diagrams, results, and screenshots.


## Live application readiness (2026-12-01)

A local startup check returned HTTP 200 from `/api/health`. YOLO and FastSAM were available and the depth loop was active. No camera frame was present because the browser camera was not started during the check. The current `.env` contains no `GEMINI_API_KEY`, and Claude Code reports `loggedIn=false`. A live VLM answer therefore needs either a Gemini API key in the local `.env` file or a Claude Code sign-in before the presentation. Do not commit `.env` or share API keys in chat.
