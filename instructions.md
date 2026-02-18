### **MTP-2 Architecture Evolution: Fixed-K to Context-Adaptive Keypoints**

| Component | **Current Architecture (Before)** | **Proposed Architecture (After)** |
| --- | --- | --- |
| **Output Layer** | The `FAN` model's final `l_i` layers predict `n_points` channels (e.g., 66). | The final `l_i` layers are modified to output a **single-channel Saliency Map** representing universal keypoint probability. |
| **Keypoint Logic** | Uses `SoftArgmax2D` to force exactly one point per channel, regardless of visual data quality. | Replaces `SoftArgmax2D` with **Local Maxima Detection (NMS)** to find all potential keypoint candidates. |
| **Context Integration** | Global context is used implicitly by the backbone to refine heatmaps. | A dedicated **Adaptive Threshold Branch** (using Global Average Pooling) explicitly predicts an image-specific threshold . |
| **Gating Mechanism** | No gating; the model is forced to output `npts` keypoints for every input image. | **Learnable Gating:** Only points in the saliency map that exceed the context-predicted threshold  are kept. |
| **Output Dimension** | Returns a fixed-size tensor of coordinates with shape `[Batch, n_points, 2]`. | Returns a **variable-length set** of coordinates , where the quantity  scales with image complexity. |

---

### **Detailed Code Changes Required**

#### **1. `model_fan/MTFAN.py` Updates**

* **Backbone Modification:** Update the `FAN` class's final convolutional layers (`self.l_0`, `self.l_1`, etc.) to use `out_channels=1` instead of `n_points`.
* **Saliency Activation:** Apply a `Sigmoid` function to the final `FAN` output to ensure heatmap values are bounded between 0 and 1.
* **Threshold Module:** Implement a new `AdaptiveThresholdHead` inside `FAN` that pools the 256-dim features from the `ll` layer and uses a small MLP to output the scalar threshold .

#### **2. `model_fan/model.py` Updates**

* **Initialization:** Update the `Generator` and `model` classes to handle variable-length inputs instead of being hardcoded to `npts`.
* **Forward Pass:** Replace the logic in `forward()` that calls `self.BOT(H)` (the fixed-point bottleneck) with a new `AdaptiveExtraction` function.
* **Loss Function Adjustments:** Ensure the `PerceptualLoss` and `SelfLoss` can accommodate the reconstructed image generated from a variable number of input points.

#### **3. `utils_fan/helper_functions.py` Updates**

* **Point Extraction Logic:** Implement a utility function to perform Non-Maximum Suppression (NMS) on the single-channel saliency map to identify discrete peaks.
* **Dynamic Masking:** Apply the image-specific threshold  to the peaks to produce the final variable list of keypoints for the frame.

---

### **Core Objective**

The transition shifts the model from a **"where are these specific points?"** approach to a **"how many important points are in this specific scene?"** approach. This allows the system to automatically increase keypoint density for complex scenes (like public crossings) and decrease it for simple scenes, optimizing the input data for the subsequent **VRNN** video dynamics modeling phase.