# Bringing Sketches to Life with Generative AI

A sketch-to-image generation system using **Stable Diffusion and ControlNet** to transform simple hand-drawn sketches into realistic, visually compelling images while preserving their original structure.

## 1. Project Overview

The objective of this project is to explore how generative AI can transform sketches into realistic images while maintaining the structural information provided by the original drawings.

Text-to-image models such as Stable Diffusion can generate visually impressive images from natural-language descriptions. However, controlling the spatial arrangement, shapes, and composition of generated content using text alone can be challenging.

To address this, this project uses **ControlNet**, which provides additional visual conditioning to pretrained diffusion models. By supplying a sketch as a conditioning image, the generation process can be guided by the outlines and structure of the original drawing.

The project investigates how different ControlNet conditioning strengths influence the generated images and explores the relationship between visual guidance and textual prompts.

## 2. Technical Approach

The implemented pipeline consists of the following stages:

1. **Sketch preprocessing:** Input sketches are processed using Python and OpenCV to produce clean conditioning images.
2. **Visual conditioning:** The processed sketches are supplied to a pretrained ControlNet Scribble model.
3. **Image generation:** Stable Diffusion 1.5 generates images guided by both the conditioning image and a textual prompt.
4. **Parameter experimentation:** Different ControlNet conditioning strengths are tested while keeping other generation parameters fixed.
5. **Result comparison:** Generated images are compared with their corresponding original sketches.

### Models and Technologies

| Component | Technology |
|---|---|
| Base generative model | Stable Diffusion 1.5 |
| Conditioning model | ControlNet Scribble |
| Model framework | Hugging Face Diffusers |
| Deep learning framework | PyTorch |
| Image preprocessing | OpenCV |
| Image handling | Pillow |
| Experiment visualization | Matplotlib |
| Experiment records | Pandas |
| Development environment | Google Colab |
| Version control | Git and GitHub |

### Model Configuration

- Base model: `runwayml/stable-diffusion-v1-5`
- ControlNet model: `lllyasviel/control_v11p_sd15_scribble`
- Scheduler: UniPC Multistep Scheduler
- Precision: FP16
- Inference steps: 30
- Guidance scale: 7.5
- Random seed: 42

The pipeline uses GPU acceleration through Google Colab.

## 3. Sketch Preprocessing

Before passing sketches to ControlNet, preprocessing is performed to obtain clean and consistent input images.

The preprocessing stage includes:

- Loading the input image.
- Converting it to grayscale.
- Inverting the image when necessary to obtain the desired foreground-background arrangement.
- Applying Gaussian blur to reduce noise.
- Applying Otsu thresholding to obtain a binary image.
- Resizing the image while maintaining its aspect ratio.
- Adding padding to obtain a consistent 512 × 512 image.

This process helps standardize the sketches before they are used for image generation.

## 4. Controlled Experiment: Effect of ControlNet Conditioning Strength

The first controlled experiment investigates how ControlNet conditioning strength affects the generated images.

Three different sketches were used:
- Car
- Fire
- Vegeta

For each sketch, three generations were performed using different ControlNet conditioning strengths.

### Experimental Parameters

| Parameter | Value |
|---|---|
| ControlNet strengths | 0.5, 1.0, 1.5 |
| Random seed | 42 |
| Inference steps | 30 |
| Guidance scale | 7.5 |
| Base model | Stable Diffusion 1.5 |
| ControlNet | Scribble |

Only the ControlNet conditioning strength was varied. The other generation parameters were kept constant to make the comparisons more controlled.

### Experimental Results

The following figure presents the original sketches alongside the generated images for each conditioning strength.

<!-- Insert your 4 × 3 comparison figure here -->

Each row corresponds to one sketch, while the columns show the original input and generated results at conditioning strengths of 0.5, 1.0, and 1.5.

### Observations

The experiment highlighted several observations:

- The generated images were influenced by the selected ControlNet conditioning strength.
- Increasing the conditioning strength did not necessarily improve the preservation of every object in the sketch.
- Some elements of the original drawings were interpreted differently or omitted during generation.
- The model's ability to preserve the overall structure depended on the characteristics and clarity of the input sketch.

An additional observation was made regarding the interaction between textual prompts and visual conditioning. More detailed prompts could significantly change the generated results.

When prompts introduced additional visual elements or details that were not present in the original sketch, higher ControlNet conditioning strengths tended to restrict the model's freedom to incorporate those additions.

These observations suggest a trade-off between following the original sketch and allowing the model to interpret additional textual instructions.

The findings are preliminary and should not be interpreted as establishing a universally optimal conditioning strength.

## 5. Prompt Engineering

During initial testing, it became apparent that prompt descriptions play an important role in determining the generated image.

Even when the conditioning image and generation parameters remain unchanged, modifying the textual prompt can produce substantially different results.

The prompt influences several aspects of generation, including:

- Object appearance and characteristics.
- Materials, textures, and colours.
- Lighting and environmental conditions.
- Visual style and realism.
- Additional details not explicitly represented in the sketch.

This highlights the importance of balancing textual instructions with visual conditioning.

A more systematic investigation of prompt specificity and its interaction with ControlNet conditioning strength would be a valuable extension of this work.

## 6. Limitations and Challenges

Several challenges were encountered during development:

**Sketch ambiguity:** The quality and clarity of the input sketch strongly influence the generated result. Ambiguous drawings can lead to incorrect interpretations or omitted objects.

**Semantic interpretation:** ControlNet provides spatial guidance but does not guarantee that every object will be semantically interpreted as intended.

**Prompt sensitivity:** Changes in prompt wording can substantially affect the generated image, even when other parameters remain unchanged.

**Structural preservation:** Increasing ControlNet conditioning strength does not guarantee perfect preservation of all sketch elements.

**Computational requirements:** Loading and running diffusion models requires GPU resources. Google Colab was therefore used for model inference instead of relying on the local development machine.

## 7. Future Work

Potential extensions of this project include:

- Investigating the interaction between prompt specificity and ControlNet conditioning strength through controlled experiments.
- Evaluating additional ControlNet models, such as Canny and Lineart.
- Testing the pipeline on a larger and more diverse collection of sketches.
- Investigating automated evaluation methods for structural preservation and semantic similarity.
- Developing an interactive interface that allows users to upload sketches, modify prompts, adjust generation parameters, and generate images.

## 8. Repository Structure

```text
Sketch2Image/
│
├── data/
│   ├── sketches/
│   └── processed/
│
├── outputs/
│   ├── generated/
│   └── comparisons/
│
├── notebooks/
│   └── Sketch2Image_ControlNet.ipynb
│
├── src/
│   ├── environment_test.py
│   └── preprocessing.py
│
├── docs/
│
├── requirements.txt
├── README.md
└── .gitignore
```

Generated images, experiment records, and notebooks can be organized in their corresponding directories. The structure may evolve as additional functionality is implemented.

## 9. Running the Project

### Requirements

- Python 3.x
- Google Colab with GPU runtime
- A Google account
- Internet connection to download pretrained models

### Step 1: Clone the repository

```bash
git clone https://github.com/MuhammadUsaid/Sketch2Image.git
cd Sketch2Image
```

### Step 2: Install local preprocessing dependencies

```bash
pip install -r requirements.txt
```

### Step 3: Run preprocessing

Use the preprocessing implementation in `src/preprocessing.py` to prepare the input sketches.

Place the original sketches in:

```text
data/sketches/
```

Save the processed conditioning images in:

```text
data/processed/
```

### Step 4: Run image generation in Google Colab

Open the notebook:

```text
notebooks/Sketch2Image_ControlNet.ipynb
```

Select a GPU runtime and execute the notebook cells in order to:

1. Install the required dependencies.
2. Upload a processed sketch.
3. Load Stable Diffusion and ControlNet.
4. Configure the prompt and generation parameters.
5. Generate and save the resulting images.

The notebook contains the implementation of the controlled conditioning-strength experiment.

## 10. Reproducibility

To reproduce the initial controlled experiment, use the following configuration:

```python
CONTROLNET_STRENGTHS = [0.5, 1.0, 1.5]

SEED = 42
INFERENCE_STEPS = 30
GUIDANCE_SCALE = 7.5
```

A generator initialized with the same seed is used for each conditioning strength:

```python
generator = torch.Generator(device="cuda").manual_seed(42)
```

This helps maintain a consistent starting noise configuration across the three generations.

For meaningful comparisons, the same input sketch, prompt, model configuration, and generation settings should be maintained while varying only the parameter under investigation.

Exact reproducibility can still depend on the software versions, hardware, and numerical execution environment.

## 11. References

1. Zhang, L., Rao, A., and Agrawala, M. (2023). [Adding Conditional Control to Text-to-Image Diffusion Models](https://arxiv.org/abs/2302.05543). ICCV 2023.
2. Rombach, R. et al. (2022). [High-Resolution Image Synthesis with Latent Diffusion Models](https://arxiv.org/abs/2112.10752). CVPR 2022.
3. [Hugging Face Diffusers Documentation](https://huggingface.co/docs/diffusers/index).
4. [Stable Diffusion v1.5](https://huggingface.co/runwayml/stable-diffusion-v1-5).
5. [ControlNet Scribble v1.1](https://huggingface.co/lllyasviel/control_v11p_sd15_scribble).

---

**Project:** Bringing Sketches to Life with Generative AI

**Implementation:** Python, PyTorch, Hugging Face Diffusers, Stable Diffusion and ControlNet.
