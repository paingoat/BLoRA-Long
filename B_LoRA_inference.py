# %% [markdown]
# <a href="https://colab.research.google.com/github/yardenfren1996/B-LoRA/blob/main/B_LoRA_inference.ipynb" target="_parent"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/></a>

# %%
# transformers 5.8+ needs huggingface_hub>=1.5 (e.g. is_offline_mode). Pinning hub<0.23 for diffusers 0.25 breaks that stack.
# diffusers>=0.31 keeps lora_state_dict / load_lora_into_unet (PEFT backend) and works with modern hub.
!pip install -q -U "accelerate" "huggingface_hub>=1.5,<2" "diffusers>=0.31.0,<0.40" "peft>=0.13.0"

# %% [markdown]
# **Hugging Face — cache và token.** Chạy cell này *trước* `import diffusers` để `HF_HOME` áp cho mọi tải model.
# Paste token của bạn vào `HF_TOKEN_VALUE` nếu cần (repo private).

# %%
import os
from pathlib import Path

try:
    import google.colab  # type: ignore  # noqa: F401

    HF_CACHE_ROOT = Path("/workspace/data")
except ImportError:
    HF_CACHE_ROOT = Path.home() / ".cache" / "huggingface"

os.environ["HF_HOME"] = str(HF_CACHE_ROOT)
os.environ["HF_HUB_CACHE"] = str(HF_CACHE_ROOT / "hub")
os.environ["TRANSFORMERS_CACHE"] = str(HF_CACHE_ROOT / "transformers")

(HF_CACHE_ROOT / "hub").mkdir(parents=True, exist_ok=True)
(HF_CACHE_ROOT / "transformers").mkdir(parents=True, exist_ok=True)

# https://huggingface.co/settings/tokens — chỉ dùng khi notebook không push/public
HF_TOKEN_VALUE = ""

if HF_TOKEN_VALUE:
    os.environ["HF_TOKEN"] = HF_TOKEN_VALUE
    from huggingface_hub import login

    login(token=HF_TOKEN_VALUE, add_to_git_credential=False)

# %%
import torch
from diffusers import StableDiffusionXLPipeline, AutoencoderKL
from blora_utils import BLOCKS, filter_lora, scale_lora
import matplotlib.pyplot as plt

def plot_images(images, titles=None, figsize=(15, 5)):
    fig, axes = plt.subplots(1, len(images), figsize=figsize)

    for i, img in enumerate(images):
        axes[i].imshow(img)
        if titles:
            axes[i].set_title(titles[i])
        axes[i].axis('off')

    plt.show()

# %%
vae = AutoencoderKL.from_pretrained("madebyollin/sdxl-vae-fp16-fix", torch_dtype=torch.float16)
pipeline = StableDiffusionXLPipeline.from_pretrained(
        "stabilityai/stable-diffusion-xl-base-1.0",
        vae=vae,
        torch_dtype=torch.float16,
    ).to("cuda")

# %% [markdown]
# ## Inference
# In the following code, we will show few examples of how to utilize B-LoRA.
# You can use our B-LoRAs from the HF 🤗 library `lora-library` in the following template: `lora-library/B-LoRA-<Name>`.
# Or you can train your own B-LoRAs

# %% [markdown]
# | Image | Name  | Instance Prompt |
# |-----------|-----------|-----------|
# | <img src="https://b-lora.github.io/B-LoRA/static/figures/content_images/bull.jpg" alt="bull" width="200" height="200"> | <font size="5">bull</font> | <font size="5">A [v3]</font> |
# | <img src="https://b-lora.github.io/B-LoRA/static/figures/content_images/teddybear.jpg" alt="teddybear" width="200" height="200"> | <font size="5">teddybear</font> | <font size="5">A [v18]</font> |
# | <img src="https://b-lora.github.io/B-LoRA/static/figures/content_images/wolf_plushie.jpg" alt="wolf_plushie" width="200" height="200"> | <font size="5">wolf_plushie</font> | <font size="5">A [v38]</font> |
# | <img src="https://b-lora.github.io/B-LoRA/static/figures/style_images/pen_sketch.jpeg" alt="pen_sketch" width="200" height="200"> | <font size="5">pen_sketch</font> | <font size="5">A [v30] |
# | <img src="https://b-lora.github.io/B-LoRA/static/figures/style_images/cartoon_line.png" alt="cartoon_line" width="200" height="200"> | <font size="5">cartoon_line</font> | <font size="5">A [v5] |
# | <img src="https://b-lora.github.io/B-LoRA/static/figures/content_images/dog2.jpg" alt="dog2" width="200" height="200"> | <font size="5">dog2</font> | <font size="5">A [v] dog</font> |
# 

# %% [markdown]
# Note that the last example of `dog2` is different, as it was trained on multiple images for recontextualization, as we will demonstrate next.

# %% [markdown]
# ![apps method](https://b-lora.github.io/B-LoRA/static/figures/apps_method1.png)

# %%
def _strip_unet_prefix_lora(sd: dict) -> dict:
    """lora_state_dict uses pipeline-relative keys (unet....); load_lora_into_unet passes pipe.unet, so PEFT expects no unet. prefix."""
    prefix = "unet."
    out = {}
    for k, v in sd.items():
        out[k[len(prefix) :] if k.startswith(prefix) else k] = v
    return out


def load_b_lora_to_unet(pipe, content_lora_model_id: str = '', style_lora_model_id: str = '', content_alpha: float = 1.,
                            style_alpha: float = 1.) -> None:
        try:
            # Get Content B-LoRA SD
            if content_lora_model_id:
                content_B_LoRA_sd, _ = pipe.lora_state_dict(content_lora_model_id)
                content_B_LoRA = filter_lora(content_B_LoRA_sd, BLOCKS['content'])
                content_B_LoRA = scale_lora(content_B_LoRA, content_alpha)
            else:
                content_B_LoRA = {}

            # Get Style B-LoRA SD
            if style_lora_model_id:
                style_B_LoRA_sd, _ = pipe.lora_state_dict(style_lora_model_id)
                style_B_LoRA = filter_lora(style_B_LoRA_sd, BLOCKS['style'])
                style_B_LoRA = scale_lora(style_B_LoRA, style_alpha)
            else:
                style_B_LoRA = {}

            # Merge B-LoRAs SD
            res_lora = {**content_B_LoRA, **style_B_LoRA}
            res_lora = _strip_unet_prefix_lora(res_lora)

            # Load
            pipe.load_lora_into_unet(res_lora, None, pipe.unet)
        except Exception as e:
            raise type(e)(f'failed to load_b_lora_to_unet, due to: {e}')

# %% [markdown]
# ## Image Stylization Based On Image Style Reference

# %%
content_B_LoRA_path = 'lora-library/B-LoRA-teddybear'
style_B_LoRA_path = 'lora-library/B-LoRA-pen_sketch'
content_alpha,style_alpha = 1,1.1

# %%
load_b_lora_to_unet(pipeline, content_B_LoRA_path, style_B_LoRA_path, content_alpha, style_alpha)

# %% [markdown]
# ### Dynamic attention injection (optional)
# Cross-attention additive mask: **conditional** half of the CFG batch (second half, matching `negative | positive` embed order in diffusers SDXL) spikes columns for the content token `[v18]` in `up_blocks.0.attentions.0` and style token `[v30]` in `up_blocks.0.attentions.1`. Unconditional half is unmasked. Set `USE_DYNAMIC_INJECTION = False` to skip.

# %%
USE_DYNAMIC_INJECTION = True
_prev_attn_processors = None
prompt = 'A [v18] in [v30] style'
if USE_DYNAMIC_INJECTION:
    from dynamic_injection_attn import apply_dynamic_injection_processors, resolve_injection_indices_for_prompt

    _ci, _si = resolve_injection_indices_for_prompt(pipeline, prompt, "[v18]", "[v30]")
    _prev_attn_processors = apply_dynamic_injection_processors(
        pipeline.unet,
        content_target_idx=_ci,
        style_target_idx=_si,
        cfg_split=True,
    )

# %%
image = pipeline(prompt,generator=torch.Generator(device="cuda").manual_seed(48), num_images_per_prompt=1).images[0].resize((512,512))
image

# %%
if USE_DYNAMIC_INJECTION and _prev_attn_processors is not None:
    pipeline.unet.set_attn_processor(_prev_attn_processors)
    _prev_attn_processors = None

# %% [markdown]
# ### Unload B-LoRA

# %%
pipeline.unload_lora_weights()

# %% [markdown]
# ## Image Stylization Based On Text Reference

# %%
content_B_LoRA_path = 'lora-library/B-LoRA-bull'
style_B_LoRA_path = ''
content_alpha,style_alpha = 1,1

# %%
load_b_lora_to_unet(pipeline, content_B_LoRA_path, style_B_LoRA_path, content_alpha, style_alpha)

# %%
prompt = 'A [v3] made of gold'
image = pipeline(prompt,generator=torch.Generator(device="cuda").manual_seed(48), num_images_per_prompt=1).images[0].resize((512,512))
image

# %% [markdown]
# ### Unload B-LoRA

# %%
pipeline.unload_lora_weights()

# %% [markdown]
# ## Consistent Style Generation

# %%
content_B_LoRA_path = ''
style_B_LoRA_path = 'lora-library/B-LoRA-village_oil'
content_alpha,style_alpha = 1, 1.2

# %%
load_b_lora_to_unet(pipeline, content_B_LoRA_path, style_B_LoRA_path, content_alpha, style_alpha)

# %% [markdown]
# ### Dynamic attention injection (optional, style-only)
# Chỉ sửa cross-attn ở **style block** B-LoRA; index token ``[v50]`` **khác nhau theo từng prompt**, nên mỗi cell gọi ``with cs_injection_ctx(prompt):`` trước ``pipeline(...)``. Đặt ``USE_DYNAMIC_INJECTION_CS = True`` để bật; ``STYLE_INSTANCE_TOKEN`` phải khớp chuỗi trong prompt (mặc định ``[v50]``).

# %%
USE_DYNAMIC_INJECTION_CS = False
STYLE_INSTANCE_TOKEN = "[v50]"

from contextlib import nullcontext

from dynamic_injection_attn import style_dynamic_injection


def cs_injection_ctx(prompt: str):
    if USE_DYNAMIC_INJECTION_CS:
        return style_dynamic_injection(pipeline, prompt, STYLE_INSTANCE_TOKEN)
    return nullcontext()

# %%
from pathlib import Path
from datetime import datetime
import re

prompt = "sky in [v50] style"

safe = re.sub(r'[^\w\s-]', '', prompt, flags=re.UNICODE)
safe = re.sub(r'[-\s]+', '_', safe).strip('_')[:80]  
ts = datetime.now().strftime("%Y%m%d_%H%M%S")
sa = float(style_alpha)
wtag = f"w{int(sa)}" if sa == int(sa) else f"w{str(sa).replace('.', '_')}"
out = Path("results") / f"{safe}_{wtag}_{ts}.png"
out.parent.mkdir(parents=True, exist_ok=True)

with cs_injection_ctx(prompt):
    image = pipeline(
        prompt,
        generator=torch.Generator(device="cuda").manual_seed(35345),
        num_images_per_prompt=1,
    ).images[0].resize((512, 512))
image.save(out)
image

# %%
from pathlib import Path
from datetime import datetime
import re

prompt = "A car in [v50] style"

safe = re.sub(r'[^\w\s-]', '', prompt, flags=re.UNICODE)
safe = re.sub(r'[-\s]+', '_', safe).strip('_')[:80]  
ts = datetime.now().strftime("%Y%m%d_%H%M%S")
out = Path("results") / f"{safe}_{ts}.png"
out.parent.mkdir(parents=True, exist_ok=True)

with cs_injection_ctx(prompt):
    image = pipeline(
        prompt,
        generator=torch.Generator(device="cuda").manual_seed(24534),
        num_images_per_prompt=1,
    ).images[0].resize((512, 512))
image.save(out)
image

# %%
from pathlib import Path
from datetime import datetime
import re

prompt = "A cat in [v50] style"

safe = re.sub(r'[^\w\s-]', '', prompt, flags=re.UNICODE)
safe = re.sub(r'[-\s]+', '_', safe).strip('_')[:80]  
ts = datetime.now().strftime("%Y%m%d_%H%M%S")
out = Path("results") / f"{safe}_{ts}.png"
out.parent.mkdir(parents=True, exist_ok=True)

with cs_injection_ctx(prompt):
    image = pipeline(
        prompt,
        generator=torch.Generator(device="cuda").manual_seed(345435),
        num_images_per_prompt=1,
    ).images[0].resize((512, 512))
image.save(out)
image

# %%
from pathlib import Path
from datetime import datetime
import re

prompt = "A fountain surrounded by sunflowers in [v50] style"

safe = re.sub(r'[^\w\s-]', '', prompt, flags=re.UNICODE)
safe = re.sub(r'[-\s]+', '_', safe).strip('_')[:80]  
ts = datetime.now().strftime("%Y%m%d_%H%M%S")
out = Path("results") / f"{safe}_{ts}.png"
out.parent.mkdir(parents=True, exist_ok=True)

with cs_injection_ctx(prompt):
    image = pipeline(
        prompt,
        generator=torch.Generator(device="cuda").manual_seed(2234422),
        num_images_per_prompt=1,
    ).images[0].resize((512, 512))
image.save(out)
image

# %%
from pathlib import Path
from datetime import datetime
import re

prompt = "A Japanese torii gate in autumn in [v50] style"

safe = re.sub(r'[^\w\s-]', '', prompt, flags=re.UNICODE)
safe = re.sub(r'[-\s]+', '_', safe).strip('_')[:80]  
ts = datetime.now().strftime("%Y%m%d_%H%M%S")
out = Path("results") / f"{safe}_{ts}.png"
out.parent.mkdir(parents=True, exist_ok=True)

with cs_injection_ctx(prompt):
    image = pipeline(
        prompt,
        generator=torch.Generator(device="cuda").manual_seed(345435),
        num_images_per_prompt=1,
    ).images[0].resize((512, 512))
image.save(out)
image

# %%
from pathlib import Path
from datetime import datetime
import re

prompt = "A torii in [v50] style"

safe = re.sub(r'[^\w\s-]', '', prompt, flags=re.UNICODE)
safe = re.sub(r'[-\s]+', '_', safe).strip('_')[:80]  
ts = datetime.now().strftime("%Y%m%d_%H%M%S")
out = Path("results") / f"{safe}_{ts}.png"
out.parent.mkdir(parents=True, exist_ok=True)

with cs_injection_ctx(prompt):
    image = pipeline(
        prompt,
        generator=torch.Generator(device="cuda").manual_seed(345435),
        num_images_per_prompt=1,
    ).images[0].resize((512, 512))
image.save(out)
image

# %%
from pathlib import Path
from datetime import datetime
import re

prompt = "A coffee shop in [v50] style"

safe = re.sub(r'[^\w\s-]', '', prompt, flags=re.UNICODE)
safe = re.sub(r'[-\s]+', '_', safe).strip('_')[:80]  
ts = datetime.now().strftime("%Y%m%d_%H%M%S")
out = Path("results") / f"{safe}_{ts}.png"
out.parent.mkdir(parents=True, exist_ok=True)

with cs_injection_ctx(prompt):
    image = pipeline(
        prompt,
        generator=torch.Generator(device="cuda").manual_seed(345435),
        num_images_per_prompt=1,
    ).images[0].resize((512, 512))
image.save(out)
image

# %%
from pathlib import Path
from datetime import datetime
import re

prompt = "A outdoor coffee shop in [v50] style"

safe = re.sub(r'[^\w\s-]', '', prompt, flags=re.UNICODE)
safe = re.sub(r'[-\s]+', '_', safe).strip('_')[:80]  
ts = datetime.now().strftime("%Y%m%d_%H%M%S")
out = Path("results") / f"{safe}_{ts}.png"
out.parent.mkdir(parents=True, exist_ok=True)

with cs_injection_ctx(prompt):
    image = pipeline(
        prompt,
        generator=torch.Generator(device="cuda").manual_seed(345435),
        num_images_per_prompt=1,
    ).images[0].resize((512, 512))
image.save(out)
image

# %%
from pathlib import Path
from datetime import datetime
import re

prompt = "A smartphone in [v50] style"

safe = re.sub(r'[^\w\s-]', '', prompt, flags=re.UNICODE)
safe = re.sub(r'[-\s]+', '_', safe).strip('_')[:80]  
ts = datetime.now().strftime("%Y%m%d_%H%M%S")
out = Path("results") / f"{safe}_{ts}.png"
out.parent.mkdir(parents=True, exist_ok=True)

with cs_injection_ctx(prompt):
    image = pipeline(
        prompt,
        generator=torch.Generator(device="cuda").manual_seed(345435),
        num_images_per_prompt=1,
    ).images[0].resize((512, 512))
image.save(out)
image

# %%
from pathlib import Path
from datetime import datetime
import re

prompt = "A mountain in [v50] style"

safe = re.sub(r'[^\w\s-]', '', prompt, flags=re.UNICODE)
safe = re.sub(r'[-\s]+', '_', safe).strip('_')[:80]  
ts = datetime.now().strftime("%Y%m%d_%H%M%S")
out = Path("results") / f"{safe}_{ts}.png"
out.parent.mkdir(parents=True, exist_ok=True)

with cs_injection_ctx(prompt):
    image = pipeline(
        prompt,
        generator=torch.Generator(device="cuda").manual_seed(345435),
        num_images_per_prompt=1,
    ).images[0].resize((512, 512))
image.save(out)
image

# %%
from pathlib import Path
from datetime import datetime
import re

prompt = "A snow mountain in [v50] style"

safe = re.sub(r'[^\w\s-]', '', prompt, flags=re.UNICODE)
safe = re.sub(r'[-\s]+', '_', safe).strip('_')[:80]  
ts = datetime.now().strftime("%Y%m%d_%H%M%S")
out = Path("results") / f"{safe}_{ts}.png"
out.parent.mkdir(parents=True, exist_ok=True)

with cs_injection_ctx(prompt):
    image = pipeline(
        prompt,
        generator=torch.Generator(device="cuda").manual_seed(345435),
        num_images_per_prompt=1,
    ).images[0].resize((512, 512))
image.save(out)
image

# %%
from pathlib import Path
from datetime import datetime
import re

prompt = "A girl sleeping on a pool surrounded by fishes [v50] style"

safe = re.sub(r'[^\w\s-]', '', prompt, flags=re.UNICODE)
safe = re.sub(r'[-\s]+', '_', safe).strip('_')[:80]  
ts = datetime.now().strftime("%Y%m%d_%H%M%S")
out = Path("results") / f"{safe}_{ts}.png"
out.parent.mkdir(parents=True, exist_ok=True)

with cs_injection_ctx(prompt):
    image = pipeline(
        prompt,
        generator=torch.Generator(device="cuda").manual_seed(345435),
        num_images_per_prompt=1,
    ).images[0].resize((512, 512))
image.save(out)
image

# %% [markdown]
# ### Unload B-LoRA

# %%
pipeline.unload_lora_weights()

# %% [markdown]
# ## B-LoRA for Personalization

# %%
content_B_LoRA_path = 'lora-library/B-LoRA-multi-dog2'
style_B_LoRA_path = 'lora-library/B-LoRA-wolf_plushie'
content_alpha,style_alpha = 1,1.1

# %%
load_b_lora_to_unet(pipeline, content_B_LoRA_path, style_B_LoRA_path, content_alpha, style_alpha)

# %%
prompt = 'A [v] dog playing with a ball in [v38] style'
image = pipeline(prompt,generator=torch.Generator(device="cuda").manual_seed(12), num_images_per_prompt=1).images[0].resize((512,512))
image

# %% [markdown]
# ### Unload B-LoRA

# %%
pipeline.unload_lora_weights()


