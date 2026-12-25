<!-- SECOURSES:START -->
<div align="center">

# Paints-Undo App: Turn Any Image Into a Drawing Process Video

**SECourses version of Paints-Undo that shows how a picture could have been drawn, as key frames and a video, with only 7 GB VRAM at 1024 pixels.**

<a href="https://www.patreon.com/posts/121228327"><img src="https://img.shields.io/badge/Patreon-Get%20the%20files-F96854?style=for-the-badge&amp;logo=patreon&amp;logoColor=white" alt="Paints-UNDO Premium App: 1-Click Installers for Windows &amp; Cloud"></a>
<a href="https://furkangozukara.com/apps/paints-undo-premium-app-1-click-installers-for-windows-cloud/"><img src="https://img.shields.io/badge/Guide-furkangozukara.com-0EA5E9?style=for-the-badge&amp;logo=readthedocs&amp;logoColor=white" alt="Guide on furkangozukara.com"></a>
<a href="https://www.youtube.com/watch?v=hzKSt5WUAm0"><img src="https://img.shields.io/badge/YouTube-SECourses-C50C0C?style=for-the-badge&amp;logo=youtube&amp;logoColor=white" alt="SECourses video tutorial on YouTube"></a>
<a href="https://discord.com/servers/software-engineering-courses-secourses-772774097734074388"><img src="https://img.shields.io/badge/Discord-Community-5865F2?style=for-the-badge&amp;logo=discord&amp;logoColor=white" alt="SECourses Discord community"></a>

</div>

> [!IMPORTANT]
> **This copy is made for SECourses Patreon members.** Get the 1-click installer, the files and every update from this Patreon post: **[Paints-UNDO Premium App: 1-Click Installers for Windows & Cloud](https://www.patreon.com/posts/121228327)**
>
> Not a member, or have a question about the SECourses files? Ask me through [the About page of furkangozukara.com](https://furkangozukara.com/about/).
>
> Original project: [lllyasviel/Paints-UNDO](https://github.com/lllyasviel/Paints-UNDO)

Paints-Undo takes a finished picture and works backwards. It creates the steps an artist could have taken, from the first sketch to the final colors, and turns them into a drawing video. The models are the work of lllyasviel.

This repository is the SECourses edition of the app. It runs a faster pipeline with new libraries, needs far less VRAM and has presets and a simpler interface. The installers on Patreon set it up on Windows, RunPod, SimplePod and Massed Compute.

## What you get

- Only 7 GB VRAM at 1024 pixels with all three memory options on, while the official code used more than 25 GB
- Generate Prompt writes the prompt from your picture and fills in both later steps
- Low VRAM Mode, Tiled VAE for key frames and Tiled VAE for the video
- Automatic image size that fits your picture
- Your own presets, with the last used one loaded at the next start
- All settings on the interface, with good starting values
- Fast xFormers attention with Triton
- Works with RTX 3000, 4000 and 5000 cards and cloud GPUs such as H100, H200 and RTX PRO 6000

## 📺 Video tutorials

<table>
<tr>
<td width="50%" align="center" valign="top"><a href="https://www.youtube.com/watch?v=hzKSt5WUAm0"><img src="https://img.youtube.com/vi/hzKSt5WUAm0/maxresdefault.jpg" width="100%" alt="AI Song Remix on Your Own PC With Zero Watermarks: ACE-Step 1.5 XL Full Remix Guide"></a><br><a href="https://www.youtube.com/watch?v=hzKSt5WUAm0"><b>AI Song Remix on Your Own PC With Zero Watermarks: ACE-Step 1.5 XL Full Remix Guide</b></a><br><a href="https://furkangozukara.com/videos/the-ultimate-local-ai-update-just-dropped-ace-step-1-5-paints-undo/">Chapters, notes and transcript</a></td>
</tr>
</table>

## 🚀 How to install

1. Prepare Windows once with Python 3.11, FFmpeg, CUDA, cuDNN, the C++ tools and Git. The [PC setup guide](https://furkangozukara.com/guides/ai-requirements-installer-windows-ubuntu/) does it in one run, and the [requirements video](https://youtu.be/DrhUHnYfwC0) shows each step.
2. Download the zip from the [Paints-Undo post on Patreon](https://www.patreon.com/posts/121228327) and extract it.
3. Run `Windows_Install_Update.bat`. It creates its own Python environment and leaves your other apps alone.
4. Start the app. The models are downloaded on the first launch.

Linux users can run the Massed Compute scripts. RunPod and SimplePod have their own instruction file in the zip.

## 🎨 From picture to drawing video

| Step | Button | Result |
| --- | --- | --- |
| 1 | Generate Prompt | Tags that describe your picture, copied to the next steps |
| 2 | Generate Key Frames | Single pictures at chosen points of the drawing process |
| 3 | Generate Video | The frames between the key frames, joined to one video |

**Operation Steps** sets the points in time for the key frames. High numbers are close to the empty canvas, low numbers close to the finished picture. You can type them in any order and the app sorts them.

Drawings and illustrations are what the model was made for. Not every picture gives a believable process, so try another seed or other steps when the first result looks wrong.

## 🖼️ Screenshots

<img width="1500" alt="Files of the Paints-Undo installer zip by SECourses" src="https://github.com/user-attachments/assets/4ccc23fb-31f7-4fa8-b1a4-63ab912a51d9" />

<img width="1500" alt="Paints-Undo app with picture upload, prompt and presets" src="https://github.com/user-attachments/assets/d8bda6e4-b9d6-4ed4-a667-c3d76997e5c1" />

<img width="1500" alt="Paints-Undo key frame settings and results" src="https://github.com/user-attachments/assets/e84998e2-0a2c-4189-9d0a-726546ad98f2" />

<img width="1500" alt="Paints-Undo video step with the generated drawing video" src="https://github.com/user-attachments/assets/90bc2d53-0a29-462f-a295-477ad1df9dad" />

## 📁 What the files do

| File or folder | Purpose |
| --- | --- |
| `gradio_app.py` | The SECourses app |
| `diffusers_helper/`, `diffusers_vdm/` | Image and video model code |
| `wd14tagger.py` | Writes the prompt from the picture |
| `memory_management.py` | Moves models between GPU and RAM |
| `presets/` | The default preset and your own |
| `imgs/` | Example pictures |
| `scripts/benchmark_tiled_vae.py` | Measures the Tiled VAE option |

Original project: [lllyasviel/Paints-UNDO](https://github.com/lllyasviel/Paints-UNDO).

## 📖 Guides on furkangozukara.com

- [Paints-UNDO Premium App: 1-Click Installers for Windows & Cloud](https://furkangozukara.com/apps/paints-undo-premium-app-1-click-installers-for-windows-cloud/): Paints-UNDO from lllyasviel turns any image into drawing steps and a video that recreates it from scratch, using 7 GB VRAM at 1024px with optimizations.
- [ACE-Step 1.5 Remix, Paints-Undo & Whisper Premium: Local AI Update](https://furkangozukara.com/apps/ace-step-1-5-remix-paints-undo-whisper-premium-local-ai-update/): ACE-Step XL 1.5 Premium remix tutorial: change lyrics and language, tune strength and melody retention, regenerate parts; a full remix takes about 33 seconds.
- [AI Image Generation and Editing Apps](https://furkangozukara.com/topics/ai-image/): Text-to-image and image editing apps and guides: Qwen Image, FLUX, HiDream, SANA, Forge, Automatic1111, InstantID, IC-Light, background removal and more.
- [AI Video Generation and Animation Apps](https://furkangozukara.com/topics/ai-video/): Local and cloud AI video: Wan, FramePack, LTX, Ovi, CogVideoX, MiniMax H3, Henge video studio, talking avatars and lip sync, with 1-click installers and tutorials.
- [AI Requirements Installer for Windows and Ubuntu: Python, CUDA and C++ in One Run](https://furkangozukara.com/guides/ai-requirements-installer-windows-ubuntu/): The AI requirements installer sets up Windows or Ubuntu for local AI apps in one run: Python 3.10-3.14, CUDA 12.9 and 13.2, cuDNN 9.20, C++ tools and FFmpeg.

## 🧩 Related SECourses apps and posts

- **[ACE-Step 1.5 Remix, Paints-Undo & Whisper Premium: Local AI Update](https://www.patreon.com/posts/162268891)**: ACE-Step XL 1.5 Premium remix tutorial: change lyrics and language, tune strength and melody retention, regenerate parts; a full remix takes about 33 seconds. ([guide](https://furkangozukara.com/apps/ace-step-1-5-remix-paints-undo-whisper-premium-local-ai-update/))
- **[FramePack 1-Click Installers: Image-to-Video on Just 6 GB VRAM](https://www.patreon.com/posts/126855226)**: FramePack, lllyasviel's image-to-video model, makes 30 FPS videos up to 120 seconds long in an advanced Gradio app with Sage Attention and Teacache support. ([guide](https://furkangozukara.com/apps/framepack-1-click-installers-image-to-video-on-just-6-gb-vram/))
- **[SwarmUI Auto Installer & Ultimate Image and Video Model Downloader](https://www.patreon.com/posts/114517862)**: SwarmUI auto installer with extensions plus a unified AI models downloader for SwarmUI, ComfyUI, Automatic1111 and Forge, with 105 ready SwarmUI presets. ([guide](https://furkangozukara.com/apps/swarmui-auto-installer-ultimate-image-and-video-model-downloader/))

## ❓ Questions and answers

**Where do I download the Paints-Undo installer?**

The latest zip for Windows, RunPod, SimplePod and Massed Compute is attached to the [Paints-Undo post on Patreon](https://www.patreon.com/posts/121228327).

**How much VRAM does Paints-Undo need?**

7 GB at 1024 pixels when Low VRAM Mode and both Tiled VAE options are on. The official version used more than 25 GB.

**How do I make a speedpaint video from a picture?**

Upload the picture, press Generate Prompt, then Generate Key Frames, then Generate Video. The result is saved in the results folder.

**Is there a video tutorial for Paints-Undo?**

Yes. The Paints-Undo part of [this tutorial](https://www.youtube.com/watch?v=hzKSt5WUAm0) starts at 8:41 and covers installation, key frames and the memory options.

**What can I do when I run out of VRAM?**

Lower the image size, keep a supported ratio and turn on Low VRAM Mode and both Tiled VAE options.

## 🔗 SECourses links

[Patreon](https://www.patreon.com/c/SECourses) · [furkangozukara.com](https://furkangozukara.com/) · [YouTube](https://www.youtube.com/@SECourses) · [Discord](https://discord.com/servers/software-engineering-courses-secourses-772774097734074388) · [Stable Diffusion and generative AI hub](https://github.com/FurkanGozukara/Stable-Diffusion) · [About Dr. Furkan Gözükara](https://furkangozukara.com/about/)

<!-- SECOURSES:END -->
