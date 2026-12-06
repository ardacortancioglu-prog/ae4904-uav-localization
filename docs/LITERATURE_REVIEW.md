# Literature Review – Visual Localization of UAVs without GNSS

*AE 4904 project: GNSS-denied UAV localization from one camera image. Last updated 6 December 2026.*

This review places our project in the research on **absolute visual localization (AVL)**: finding a UAV's position by comparing its camera image with a geo-referenced map. It covers:
1. the problem and how it is usually split up,
2. classical methods,
3. learned matching,
4. retrieval and place recognition,
5. geolocation as classification or regression,
6. the public datasets,
7. synthetic data,
8. where our design choices come from and what our project adds.

Full references are at the end. Numbers like **[12]** point to that list.

---

## 1. The problem: relative vs. absolute visual localization

**Why vision?** UAVs normally rely on GNSS (GPS, Galileo, …) for position. GNSS can be lost through:
- signal blockage,
- multipath,
- **jamming and spoofing**.

When that happens, cameras are an attractive back-up: they are passive, light and cheap [4, 6]. Surveys split vision-based localization into two families [4, 5]:

| Family | Idea | Weakness |
|---|---|---|
| **Relative** (visual odometry, visual SLAM) | Track how the camera moves between frames | Errors **accumulate** (drift) with distance flown |
| **Absolute (AVL)** | Match the current image with a **geo-referenced map** (satellite or aerial orthophoto) | Needs a map; the map and the live image can look very different (season, time of day, sensor, viewpoint) |

**Absolute methods** give a position without drift, so practical systems often combine both: odometry for smooth short-term motion, AVL to correct the drift. FoundLoc [17] is an example: it anchors a visual-inertial odometry trajectory with visual place recognition, using only a downward camera, an IMU and satellite images.

**Our project is pure AVL.** One image in, one map position out, with no tracking between frames.

**Survey to start with.** Couturier and Akhloufi [1] review deep learning for UAV AVL in depth. They trace the field from vision-less methods, through classical computer vision, to deep learning.

---

## 2. Classical (hand-designed) methods

Before deep learning, AVL relied on hand-crafted image processing:

- **Edge and template matching.** Early systems compared edges of the UAV image with a geo-referenced image (for example Sobel edges) [18], or slid the UAV image over the map and scored the similarity (cross-correlation).
- **Mutual information.** Patel et al. [16] matched the UAV view with reference images rendered from Google Earth around the planned path, using mutual information as the similarity measure. This makes the comparison robust to differences in brightness and colour. Its weakness: many reference images must be stored on board [11].
- **Keypoints + robust fitting.** This is our baseline:
  1. detect distinctive points with **SIFT** [19] or the faster **ORB** [20],
  2. match their descriptors,
  3. use **RANSAC** [21] to keep only the matches that agree on one geometric transform,
  4. map the image centre through that transform to get a position.
- **Known weakness of keypoint matching:** many outliers when appearance or viewpoint changes a lot [11], for example satellite vs. drone camera, summer vs. winter, or nadir vs. oblique views.

**In our project:** our SIFT + RANSAC baseline follows this recipe. It reaches a 25 m median error, *given a rough prior position*. That it does so well is partly a property of our synthetic data: the UAV frames are rendered from the same orthophoto as the map, so there is no appearance gap (see Section 7).

---

## 3. Learned features and learned matching

Deep learning entered AVL first as a **better way to describe and match images**:

- **CNN features for alignment.** Goforth and Lucey [12] aligned UAV frames with pre-existing satellite imagery using **CNN features trained on satellite data**. They also optimised jointly over neighbouring frames, which helped in areas with few landmarks. Their setup has a single downward-facing RGB camera and a satellite map, the same as ours.
- **Season-invariant similarity.** Kinnari et al. [13] trained a CNN to judge whether a UAV image and an orthophoto show the same place, robust to **seasonal change**.
- **Learned keypoints and matchers:**
  - **SuperPoint** [22] learns the keypoints and descriptors.
  - **SuperGlue** [23] and its faster successor **LightGlue** [14] learn the matching step. LightGlue is described as a plug-and-play replacement for SuperGlue at a fraction of the run time.
  - **LoFTR** [24] matches densely without keypoints.
  - These are now common in the **fine** stage of UAV localization pipelines.

**In our project:** we do not use learned matchers. A natural extension would be to replace SIFT with SuperPoint + LightGlue in the refinement step (Section 9).

---

## 4. Retrieval and visual place recognition (VPR)

A second line of work treats localization as **image retrieval**:
1. cut the map into reference tiles,
2. compute a compact descriptor (embedding) for every tile offline,
3. at flight time, compute the descriptor of the UAV image and return the most similar tile.

Key works:
- **NetVLAD** [9] made the image descriptor trainable end-to-end. It is a CNN with a learnable VLAD pooling layer, trained with a weakly-supervised ranking loss on Street View images of the same places over time. It became the standard VPR baseline.
- **Autoencoders on rendered map images.** Bianchi and Barfoot [11] trained an autoencoder on Google Earth images rendered in a grid around the path, then compared the encoded live image with the stored encodings. Fast enough for real time.
- **Triplet embeddings.** Couturier and Akhloufi trained an encoder with a triplet loss, so that nearby (visually similar) areas are close in embedding space [10].
- **Edge-based embeddings.** Di Piazza et al. [10] compared encoders trained on edge images to improve robustness.
- **Two-stage pipelines.**
  - GLVL [15] combines large-scale retrieval of similar regions with a fine-grained matching module for the exact coordinates.
  - A 2025 paper describes retrieval-only methods as giving only coarse results that need refinement, and calls the combined retrieval-and-matching design the more reasonable one [25].
- **Aerial VPR is not ground VPR.** Moskalenko et al. [26] survey VPR for aerial imagery and highlight **weather variations and repetitive patterns** as key challenges. The VPAIR experiments point to **in-plane rotations** caused by the bird's-eye view [7].

**In our project:**
- Our classification model (A) is a close relative of retrieval with a fixed set of "tiles" (the 500 m cells). The difference is that the network learns the tiles directly as classes instead of comparing embeddings.
- We meet the same challenges the literature reports:
  - **repetitive residential street grids** cause most of our wrong-cell errors,
  - **rotation** is removed with north-up pre-processing from the known heading.

---

## 5. Geolocation as classification or regression

**Classification over geographic cells.** Outside the UAV field, **PlaNet** [2] showed that photo geolocation can be posed as **classification over geographic cells**: the earth is divided into cells, a CNN is trained on millions of geotagged photos, and it outputs a probability for each cell. Its follow-ups:
- **Müller-Budack et al.** [3] combined several cell sizes (hierarchical partitions) and scene types.
- **CPlaNet** [27] combined several partitions to get finer cells. It explicitly discusses the **trade-off of cell size**: larger cells give lower resolution, smaller cells give fewer training images per class.

**Direct regression.** The alternative is to regress coordinates or the full camera pose directly. **PoseNet** [28] regressed 6-DoF camera pose with a CNN. Later analysis showed that such pose regression behaves more like image retrieval than precise geometry, and is less accurate than structure-based methods [29].

**In our project:** we compare the families directly:

| Our model | Literature it follows | Our result (median test error) |
|---|---|---|
| **A: cell classification** (500 m cells) | PlaNet [2], Müller-Budack [3] | 205 m: limited by the cell size, as CPlaNet [27] predicts |
| **C: x/y regression** | PoseNet-style regression [28] | 72 m, needs long training |
| **Hybrid: cell + offset inside the cell** | classification + class-specific offset regression, as in object detectors' box refinement (Faster R-CNN [30]) | **48 m**: best of the three |
| Cell size 400 / 500 / 750 m | the CPlaNet trade-off [27] | 54 / 56 / 65 m at 15 epochs: 500 m was the best balance |

The hybrid gets around the cell-size trade-off. The cells stay large enough to have plenty of training images, and the offset head adds the fine position.

---

## 6. Public datasets for UAV-to-map localization

| Dataset | Year | Data | What it is used for | Why we did not use it |
|---|---|---|---|---|
| **University-1652** [8] | 2020 | Drone, satellite and ground images of 1,652 university buildings. The drone views are **synthetic**, rendered with Google Earth's 3D engine. | Drone ↔ satellite **retrieval** (target localization, drone navigation) | Retrieval of a building, not a UAV's own position; no flight trajectories |
| **SUES-200** [31] | 2023 | Real drone + satellite images of 200 scenes, drone views at 150, 200, 250 and 300 m | Cross-view retrieval across altitudes | Low altitudes, retrieval-only |
| **DenseUAV** [32] | 2023 | Over 27K UAV-view images, **densely sampled** in low-altitude urban areas, for UAV **self-positioning** | Precise positioning by retrieval | Low altitude, small campus areas |
| **VPAIR** [7] | 2022 | 2,706 query / reference pairs from a light aircraft flying more than 300 m above ground with a downward camera; references rendered from public geodata; 10,000 distractors | Aerial VPR and localization | Small for training a CNN from scratch; a 0.86 GB sample is public |
| **UAV-VisLoc** [6] | 2024 | Real drone images from 11 locations in China, with large ortho satellite maps and per-image coordinates | Predicting the UAV's coordinates on a large map | Closest to our task. Our earlier plan used it; we moved to synthetic data for exact labels, controllable conditions and more images |
| **AerialVL** (as described in [25]) | – | 11 flight sequences in Qingdao, 3.7–11 km long, with satellite images | Fine UAV-satellite alignment | Evaluation set, not a large training set |

**What this means for us:**
- **Few datasets** provide long flights, exact positions, large maps and **controllable** imaging conditions at the same time.
- That is why we built our own with the **sat2uav** generator: 132,000 images over a 10 km map, with a separate robustness set.
- The cost is the synthetic-to-real gap (next section).

---

## 7. Synthetic data and the reality gap

**Synthetic data is common in this field:**
- University-1652's drone images are rendered from Google Earth's 3D model [8].
- Bianchi and Barfoot [11] and Patel et al. [16] train or match against **rendered Google Earth views**.
- VPAIR's references are **renders of public geodata** [7].

**The risk is the *reality gap*:** a model trained on rendered images may fail on real ones. One standard countermeasure is **domain randomization** [33]: randomize the rendering (lighting, textures, noise) so much that the real world looks like "just another variation". Tobin et al. used this to transfer an object detector trained only on simulated RGB images to the real world.

**How our project relates:**
- **Partial domain randomization.** sat2uav randomizes sun position, haze, white balance, blur, noise and lens defects, and our robustness set widens these ranges further.
- **But no appearance gap between image and map.** Our UAV frames are rendered from **the same NAIP orthophoto** that serves as the map. In real use, the map would be months or years old, from a different sensor, in a different season.
- **And no 3-D buildings.** The elevation model is bare-earth, so buildings have no height or parallax.
- **Consequence:** both our CNN and the SIFT baseline will look better than they would on real flights. SIFT gains most, because its local features match almost perfectly. This is the main limitation to state in the report. Testing on a real dataset such as UAV-VisLoc [6] or VPAIR [7] would be the most valuable next step.

---

## 8. How our design choices follow from the literature

| Design choice | Literature behind it |
|---|---|
| **Absolute** localization from one image, no drift | AVL definition and motivation [1, 4] |
| **Transfer learning** from an ImageNet-pretrained **ResNet-18** [34, 35] | Standard practice; pretrained CNN features transfer well to new image tasks [36] |
| **Cells as classes** (Model A) | PlaNet [2], hierarchical cells [3] |
| **Direct regression** (Model C) | PoseNet [28] and its known limitations [29] |
| **Hybrid** cell + offset | Classification + offset regression as in Faster R-CNN [30]; gets around the cell-size trade-off of CPlaNet [27] |
| **North-up rotation** with the known heading | In-plane rotation is a key aerial challenge [7]; many AVL pipelines assume an attitude prior from the IMU [1] |
| **SIFT + RANSAC** baseline with a prior | Classical keypoint AVL [19, 21]; matches the brief's "feature-matching algorithms" |
| **Robustness set** (altitude, tilt, sun, haze, defects) | Robustness to viewpoint, altitude and weather is a central open problem [1, 26, 31] |
| **Split by flight** | Avoids near-duplicate leakage; DenseUAV notes the strong overlap between adjacent frames [32] |
| **Synthetic data with randomization** | Rendered references [7, 8, 11]; domain randomization [33] |

---

## 9. Gaps and future work

1. **Real-image evaluation.** Test the trained models on real UAV imagery, for example UAV-VisLoc [6] or VPAIR [7], to measure the real gap.
2. **Map/image appearance gap.** Render the training images from one year's imagery and use another year's (or another sensor's) imagery as the map, as in season-invariant work [13].
3. **Coarse-to-fine pipeline.** Use our Hybrid CNN as the **coarse** stage, which needs no prior, and SIFT or SuperPoint + LightGlue [14, 22] as the **fine** stage inside the predicted cell. This is the retrieval-then-matching design recommended in recent work [15, 25].
4. **Temporal filtering.** Combine per-frame estimates with odometry or a Kalman filter, as in FoundLoc [17] and Goforth and Lucey's joint optimisation [12].
5. **Generalization to new areas.** Learn embeddings for retrieval (NetVLAD [9], triplet models) instead of fixed classes, so that a new map does not require new training.
6. **3-D effects.** Render with a surface model that includes buildings, and with oblique views, to approach real low-altitude conditions [31, 32].

---

## References

1. A. Couturier, M. A. Akhloufi, "A Review on Deep Learning for UAV Absolute Visual Localization," *Drones*, vol. 8, no. 11, p. 622, 2024. https://www.mdpi.com/2504-446X/8/11/622
2. T. Weyand, I. Kostrikov, J. Philbin, "PlaNet – Photo Geolocation with Convolutional Neural Networks," *ECCV*, 2016, pp. 37–55. https://arxiv.org/abs/1602.05314
3. E. Müller-Budack, K. Pustu-Iren, R. Ewerth, "Geolocation Estimation of Photos using a Hierarchical Model and Scene Classification," *ECCV*, 2018, pp. 563–579.
4. "UAV localization in GNSS-denied outdoor environments: a review" (absolute vs. relative localization), *Satellite Navigation* (Springer), 2025. https://link.springer.com/article/10.1186/s43020-025-00162-z
5. "Vision-based localization methods under GPS-denied conditions," arXiv:2211.11988, 2022.
6. W. Xu, Y. Yao, J. Cao, Z. Wei, C. Liu, J. Wang, M. Peng, "UAV-VisLoc: A Large-scale Dataset for UAV Visual Localization," arXiv:2405.11936, 2024. https://github.com/IntelliSensing/UAV-VisLoc
7. M. Schleiss, F. Rouatbi, D. Cremers, "VPAIR – Aerial Visual Place Recognition and Localization in Large-scale Outdoor Environments," arXiv:2205.11567, 2022. https://github.com/AerVisLoc/vpair
8. Z. Zheng, Y. Wei, Y. Yang, "University-1652: A Multi-view Multi-source Benchmark for Drone-based Geo-localization," *ACM Multimedia*, 2020, pp. 1395–1403. https://arxiv.org/abs/2002.12186
9. R. Arandjelović, P. Gronat, A. Torii, T. Pajdla, J. Sivic, "NetVLAD: CNN architecture for weakly supervised place recognition," *CVPR*, 2016.
10. T. Di Piazza, E. Meinhardt-Llopis, G. Facciolo, B. Bascle, C. Abgrall, J.-C. Devaux, "Leveraging Edge Detection and Neural Networks for Better UAV Localization," arXiv:2404.06207, 2024.
11. M. Bianchi, T. D. Barfoot, "UAV Localization Using Autoencoded Satellite Images," *IEEE Robotics and Automation Letters*, 2021. arXiv:2102.05692
12. H. Goforth, S. Lucey, "GPS-Denied UAV Localization using Pre-existing Satellite Imagery," *ICRA*, 2019, pp. 2974–2980.
13. J. Kinnari, F. Verdoja, V. Kyrki, "Season-invariant GNSS-denied visual localization for UAVs," arXiv:2110.01967, 2021.
14. P. Lindenberger, P.-E. Sarlin, M. Pollefeys, "LightGlue: Local Feature Matching at Light Speed," *ICCV*, 2023. https://github.com/cvg/LightGlue
15. "Jointly Optimized Global-Local Visual Localization of UAVs" (GLVL), arXiv:2310.08082, 2023.
16. B. Patel, T. D. Barfoot, A. P. Schoellig, "Visual Localization with Google Earth Images for Robust Global Pose Estimation of UAVs," *ICRA*, 2020.
17. "FoundLoc: Vision-based Onboard Aerial Localization in the Wild," arXiv:2310.16299, 2023.
18. G. Conte, P. Doherty, "Vision-Based Unmanned Aerial Vehicle Navigation Using Geo-Referenced Information," *EURASIP Journal on Advances in Signal Processing*, 2009.
19. D. G. Lowe, "Distinctive Image Features from Scale-Invariant Keypoints," *International Journal of Computer Vision*, vol. 60, no. 2, pp. 91–110, 2004.
20. E. Rublee, V. Rabaud, K. Konolige, G. Bradski, "ORB: An efficient alternative to SIFT or SURF," *ICCV*, 2011.
21. M. A. Fischler, R. C. Bolles, "Random Sample Consensus: A Paradigm for Model Fitting with Applications to Image Analysis and Automated Cartography," *Communications of the ACM*, vol. 24, no. 6, 1981.
22. D. DeTone, T. Malisiewicz, A. Rabinovich, "SuperPoint: Self-Supervised Interest Point Detection and Description," *CVPR Workshops*, 2018.
23. P.-E. Sarlin, D. DeTone, T. Malisiewicz, A. Rabinovich, "SuperGlue: Learning Feature Matching with Graph Neural Networks," *CVPR*, 2020.
24. J. Sun, Z. Shen, Y. Wang, H. Bao, X. Zhou, "LoFTR: Detector-Free Local Feature Matching with Transformers," *CVPR*, 2021.
25. "Hierarchical Image Matching for UAV Absolute Visual Localization via Semantic and Structural Constraints," arXiv:2506.09748, 2025.
26. I. Moskalenko, A. Kornilova, G. Ferrer, "Visual place recognition for aerial imagery: A survey," arXiv:2406.00885, 2024.
27. P. H. Seo, T. Weyand, J. Sim, B. Han, "CPlaNet: Enhancing Image Geolocalization by Combinatorial Partitioning of Maps," *ECCV*, 2018. arXiv:1808.02130
28. A. Kendall, M. Grimes, R. Cipolla, "PoseNet: A Convolutional Network for Real-Time 6-DOF Camera Relocalization," *ICCV*, 2015.
29. T. Sattler, Q. Zhou, M. Pollefeys, L. Leal-Taixé, "Understanding the Limitations of CNN-based Absolute Camera Pose Regression," *CVPR*, 2019.
30. S. Ren, K. He, R. Girshick, J. Sun, "Faster R-CNN: Towards Real-Time Object Detection with Region Proposal Networks," *NeurIPS*, 2015.
31. R. Zhu et al., "SUES-200: A Multi-height Multi-scene Cross-view Image Benchmark across Drone and Satellite," *IEEE TCSVT*, 2023.
32. M. Dai, E. Zheng, Z. Feng, L. Qi, J. Zhuang, W. Yang, "Vision-Based UAV Self-Positioning in Low-Altitude Urban Environments" (DenseUAV), *IEEE Transactions on Image Processing*, 2023/2024. arXiv:2201.09201
33. J. Tobin, R. Fong, A. Ray, J. Schneider, W. Zaremba, P. Abbeel, "Domain Randomization for Transferring Deep Neural Networks from Simulation to the Real World," *IROS*, 2017. arXiv:1703.06907
34. K. He, X. Zhang, S. Ren, J. Sun, "Deep Residual Learning for Image Recognition," *CVPR*, 2016.
35. J. Deng et al., "ImageNet: A Large-Scale Hierarchical Image Database," *CVPR*, 2009.
36. J. Yosinski, J. Clune, Y. Bengio, H. Lipson, "How transferable are features in deep neural networks?," *NeurIPS*, 2014.

> **Note for the report:** entries [4, 5, 15, 17, 25] are cited here by title; take the full author lists from the linked arXiv or Springer pages before final submission. Check every page number and venue against the published versions.
