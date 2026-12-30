"""Odezva Studio — aspect ratio selector, LoRA upload button and timer for ComfyUI. No extra packages needed."""

from . import lora_upload  # noqa: F401  (registers the upload route)


class OdezvaResolution:
    """Beginner-friendly aspect-ratio preset selector outputting SD3/Krea2 LATENT directly."""

    QUALITIES = ["Low", "Medium", "High", "Max"]

    # Sizes in the order Low, Medium, High, Max. Krea 2 Turbo goes up to 2048 px per side.
    PRESETS = {
        "9:16 (Reelsko / Story)": ((768, 1360), (912, 1616), (1088, 1920), (1152, 2048)),
        "4:5 (Instagram post)": ((896, 1120), (1088, 1360), (1296, 1616), (1600, 2000)),
        "3:4 (Portret)": ((864, 1152), (1056, 1408), (1248, 1664), (1536, 2048)),
        "1:1 (Ctverec)": ((1024, 1024), (1216, 1216), (1440, 1440), (2048, 2048)),
        "5:4 (Na sirku)": ((1120, 896), (1360, 1088), (1616, 1296), (2000, 1600)),
        "4:3 (Na sirku)": ((1152, 864), (1408, 1056), (1664, 1248), (2048, 1536)),
        "16:9 (Selfie na siroko)": ((1360, 768), (1616, 912), (1920, 1088), (2048, 1152)),
        "Vlastni": None,
    }

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "pomer_stran": (list(cls.PRESETS.keys()), {"default": "9:16 (Reelsko / Story)"}),
                "vlastni_sirka": ("INT", {"default": 1088, "min": 256, "max": 4096, "step": 16}),
                "vlastni_vyska": ("INT", {"default": 1920, "min": 256, "max": 4096, "step": 16}),
                "pocet_fotek": ("INT", {"default": 1, "min": 1, "max": 8}),
                # Last on purpose: saved workflows store values by position.
                "kvalita": (cls.QUALITIES, {"default": "High"}),
            }
        }

    RETURN_TYPES = ("LATENT", "INT", "INT")
    RETURN_NAMES = ("LATENT", "sirka", "vyska")
    FUNCTION = "generate"
    CATEGORY = "Odezva Studio"

    def generate(self, pomer_stran: str, vlastni_sirka: int, vlastni_vyska: int, pocet_fotek: int, kvalita: str = "High"):
        import torch

        preset = self.PRESETS.get(pomer_stran)
        if preset is None:
            w = max(16, (int(vlastni_sirka) // 16) * 16)
            h = max(16, (int(vlastni_vyska) // 16) * 16)
        else:
            w, h = preset[self.QUALITIES.index(kvalita)]
        latent = torch.zeros([int(pocet_fotek), 16, h // 8, w // 8], dtype=torch.float32)
        return ({"samples": latent}, w, h)


NODE_CLASS_MAPPINGS = {"OdezvaResolution": OdezvaResolution}
NODE_DISPLAY_NAME_MAPPINGS = {"OdezvaResolution": "Odezva Studio · Rozliseni"}
WEB_DIRECTORY = "./web"

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "WEB_DIRECTORY"]
