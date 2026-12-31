# Roadmap

Current task: **none, 2.3 complete**. Check a box only when its acceptance criteria are met.

## Phase 1: Video processing fundamentals

- [x] 1.1 Read video metadata: `read_metadata`, `VideoMetadata.duration_seconds`
- [x] 1.2 Iterate through frames with a memory-efficient generator: `iter_frames`
- [x] 1.3 Convert BGR to RGB and display frames: `bgr_to_rgb`, `show_frame`
- [x] 1.4 Convert frames to PyTorch tensors and explain each dimension: `frame_to_tensor`
- [x] 1.5 Draw annotations: `draw_box`, `draw_marker`
- [x] 1.6 Export a video: `write_video`
- [x] 1.7 Connect the pipeline and measure processing FPS: `process_video`

## Phase 2: Ball detection

- [x] 2.1 Understand heatmap regression and build training targets: `make_heatmap`
- [x] 2.2 Read ball labels from the RacketVision dataset: `read_ball_labels`
- [x] 2.3 Turn frames and labels into training samples: `make_sample`
- [ ] Implement a simple CNN baseline from scratch
- [ ] Understand convolution, padding, stride, pooling, activations and losses
- [ ] Investigate TrackNet and multi-frame inputs
- [ ] Compare the custom CNN against existing architectures
- [ ] Evaluate precision, recall and localization error

## Phase 3: Player detection

- [ ] Understand bounding box regression
- [ ] Detect players with a pretrained YOLO model
- [ ] Filter irrelevant detections such as spectators
- [ ] Track player identities across frames
- [ ] Evaluate tracking performance

## Phase 4: Court detection

- [ ] Detect court lines and keypoints
- [ ] Learn perspective transformations and homography
- [ ] Convert image coordinates to court coordinates
- [ ] Create a top-down miniature court visualization
- [ ] Understand the limitations of monocular depth estimation

## Phase 5: Feature engineering

Label every feature as measured or estimated.

- [ ] Player positions, speed and acceleration
- [ ] Distance from court center, court coverage and recovery time
- [ ] Ball image coordinates and estimated shot direction
- [ ] Rally length and previous shot history

## Phase 6: Rally outcome prediction

- [ ] Construct a labeled dataset from recorded matches
- [ ] Split training and testing data by match
- [ ] Prevent temporal leakage: no future frame may influence a prediction
- [ ] Establish a statistical baseline
- [ ] Implement logistic regression and gradient boosting
- [ ] Implement an LSTM or other temporal network
- [ ] Compare accuracy, log loss, Brier score and calibration
- [ ] Measure performance at different rally stages

## Phase 7: Real-time inference

- [ ] Process authorized live video streams
- [ ] Implement frame buffering
- [ ] Profile bottlenecks and optimize inference
- [ ] Measure end-to-end latency
- [ ] Visualize probabilities in real time

## Phase 8: Production and portfolio

- [ ] Experiment tracking
- [ ] Unit and integration testing
- [ ] FastAPI inference service
- [ ] Docker containerization
- [ ] Interactive dashboard
- [ ] Model evaluation report
- [ ] GitHub documentation and architecture diagrams
- [ ] Record measured results for resume bullets
