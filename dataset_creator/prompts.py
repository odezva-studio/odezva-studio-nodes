"""25 identity-safe pose/angle/lighting templates for LoRA training datasets.

Zero permanent facial feature leaks (no eye color, nose shape, jaw shape, lip shape,
skin tone, or ethnicity). Identity is supplied solely by the fixed original reference
image passed independently into every API call.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class DatasetTemplate:
    id: str
    tier: int  # 1 = Small (10), 2 = Medium (18), 3 = Full (25)
    edit_instruction: str
    caption_body: str


IDENTITY_LOCK_PREFIX = (
    "Keep the exact same person and identical facial identity from the reference photo "
    "(same face proportions, eyes, nose, lips, and natural skin texture). "
    "Place this exact person in a new candid real-life smartphone photo: "
)

DATASET_TEMPLATES: tuple[DatasetTemplate, ...] = (
    # --- Tier 1: Core 10 (angles + expressions + light diversity) ---
    DatasetTemplate(
        "01_closeup_front_neutral",
        1,
        "Close-up head-and-shoulders smartphone portrait facing directly forward against a plain light indoor wall in soft window daylight, relaxed neutral expression with closed mouth, wearing a simple white crew-neck t-shirt.",
        "close-up front portrait, plain white wall, soft window daylight, neutral relaxed expression, white crew-neck t-shirt, candid smartphone photo",
    ),
    DatasetTemplate(
        "02_closeup_34_left_smile",
        1,
        "Close-up portrait turned three-quarters to the left while looking toward the camera with a gentle closed-mouth smile, wearing a black knit top inside a bright apartment room.",
        "close-up three-quarter left portrait, looking at camera, gentle closed-mouth smile, black knit top, bright indoor daylight, candid phone photo",
    ),
    DatasetTemplate(
        "03_closeup_34_right_open_smile",
        1,
        "Close-up portrait turned three-quarters to the right with a warm natural smile showing teeth slightly, natural overcast daylight outdoors near a city building wall, wearing a grey hoodie.",
        "close-up three-quarter right portrait, natural smile, overcast outdoor daylight, grey hoodie, city wall background, candid smartphone photo",
    ),
    DatasetTemplate(
        "04_side_profile_left",
        1,
        "Clean left side profile head-and-shoulders photo in soft natural window light, calm neutral expression looking off-frame, wearing a fitted black top against a soft neutral interior wall.",
        "left side profile portrait, neutral expression, soft window daylight, black fitted top, neutral indoor wall",
    ),
    DatasetTemplate(
        "05_side_profile_right",
        1,
        "Clean right side profile head-and-shoulders photo outdoors in soft shade with blurred trees in the background, relaxed expression, wearing a denim jacket over a plain tee.",
        "right side profile portrait, relaxed expression, outdoor shade, denim jacket, blurred greenery background",
    ),
    DatasetTemplate(
        "06_high_angle_selfie",
        1,
        "Casual arm's-length high-angle smartphone selfie looking slightly upward at the lens with a relaxed subtle half-smile, wearing a dark oversized sweatshirt in a bedroom.",
        "high-angle arm's-length selfie, looking up at camera, subtle half-smile, dark oversized sweatshirt, bedroom background",
    ),
    DatasetTemplate(
        "07_low_angle_portrait",
        1,
        "Casual slightly low-angle candid photo taken from chest height looking up against an overcast sky and apartment balcony railing, wearing a casual black jacket.",
        "slightly low-angle portrait, overcast sky, balcony railing, black casual jacket, natural daylight",
    ),
    DatasetTemplate(
        "08_halfbody_cafe_window",
        1,
        "Candid half-body photo sitting by a European cafe window with a ceramic coffee cup on the wooden table, looking slightly off to the side with a relaxed natural expression, wearing a beige sweater.",
        "half-body seated portrait, cafe window light, coffee cup on table, looking slightly aside, beige sweater, candid smartphone photo",
    ),
    DatasetTemplate(
        "09_halfbody_outdoor_street",
        1,
        "Half-body outdoor street snapshot standing on a European sidewalk in overcast afternoon light, hands in coat pockets, looking directly into the camera, wearing a black trench or leather jacket.",
        "half-body outdoor street photo, European sidewalk, overcast daylight, hands in pockets, black jacket, looking at camera",
    ),
    DatasetTemplate(
        "10_night_flash_indoor",
        1,
        "Spontaneous indoor nighttime snapshot taken with direct smartphone flash in a dim apartment hallway, neutral slightly tired expression, wearing a simple dark tank top.",
        "indoor night snapshot, direct smartphone flash, crisp shadow on wall, dark tank top, neutral expression, raw phone camera grain",
    ),
    # --- Tier 2: +8 shots (total 18: more body framing, hair angles, emotions) ---
    DatasetTemplate(
        "11_fullbody_standing_neutral",
        2,
        "Full-body candid photo standing naturally on a bright indoor apartment floor near a window, wearing a fitted black top, blue jeans, and white sneakers, relaxed straight posture.",
        "full-body standing photo, bright apartment room, black fitted top, blue jeans, white sneakers, natural daylight",
    ),
    DatasetTemplate(
        "12_fullbody_walking_street",
        2,
        "Full-body outdoor photo captured mid-stride walking across a quiet city crosswalk in soft afternoon daylight, wearing a cropped black jacket and straight-leg jeans.",
        "full-body walking shot, quiet city street, cropped black jacket, straight-leg jeans, afternoon daylight, candid photo",
    ),
    DatasetTemplate(
        "13_mirror_selfie_room",
        2,
        "Vertical mirror selfie in an apartment bedroom holding a white smartphone near chest level without blocking the face, wearing a simple fitted grey tee and dark pants.",
        "bedroom mirror selfie, white smartphone held at chest level, face unobstructed, grey fitted tee, dark pants, flat indoor daylight",
    ),
    DatasetTemplate(
        "14_looking_down_candid",
        2,
        "Candid head-and-shoulders photo with head tilted downward looking down toward a phone in hand, natural daylight inside a modern kitchen, wearing a casual olive sweater.",
        "candid portrait looking down, natural kitchen daylight, olive sweater, unposed expression",
    ),
    DatasetTemplate(
        "15_laughing_outdoor",
        2,
        "Spontaneous close-up photo outdoors at golden hour laughing naturally with squinted eyes and open smile, wearing a simple black cotton top.",
        "candid close-up laughing, golden hour outdoor light, open smile, black cotton top, natural warm sunlight",
    ),
    DatasetTemplate(
        "16_over_shoulder_lookback",
        2,
        "Half-body photo from behind turning the head back over the left shoulder to look straight into the camera, wearing a black leather jacket on an urban balcony.",
        "three-quarter rear portrait looking back over shoulder, direct eye contact, black leather jacket, urban balcony, overcast daylight",
    ),
    DatasetTemplate(
        "17_bed_topdown_casual",
        2,
        "Top-down arm's-length selfie lying on a bed with dark sheets looking up toward the lens with relaxed slightly parted lips, wearing a loose faded black t-shirt.",
        "top-down bed selfie, dark bedsheets, looking up at camera, faded black t-shirt, soft ceiling light, candid phone shot",
    ),
    DatasetTemplate(
        "18_car_daylight_selfie",
        2,
        "Candid smartphone selfie sitting inside a parked car driver seat during overcast daylight, looking toward the camera with a calm slight smirk, seatbelt across chest, wearing a dark hoodie.",
        "parked car interior selfie, overcast daylight through windows, seatbelt, dark hoodie, calm smirk, candid smartphone photo",
    ),
    # --- Tier 3: +7 shots (total 25: harsh lighting, tight crops, full coverage) ---
    DatasetTemplate(
        "19_ultra_closeup_face",
        3,
        "Very tight smartphone front-camera close-up framing just the face from forehead to chin in soft bathroom mirror light, neutral relaxed gaze straight into the lens.",
        "tight close-up face portrait, flat indoor light, neutral gaze into camera, natural skin texture, raw phone camera",
    ),
    DatasetTemplate(
        "20_night_street_ambient",
        3,
        "Candid outdoor nighttime half-body snapshot under warm streetlight near storefronts with natural low-light smartphone grain, wearing a dark coat, calm expression.",
        "outdoor night street portrait, ambient streetlight, storefront glow behind, dark coat, natural low-light smartphone grain",
    ),
    DatasetTemplate(
        "21_seated_couch_casual",
        3,
        "Three-quarter seated portrait leaning casually on a dark fabric sofa in natural living room window light, one arm along the backrest, wearing a simple white tank top and sweatpants.",
        "seated living room portrait, dark sofa, white tank top, sweatpants, natural window light, relaxed pose",
    ),
    DatasetTemplate(
        "22_chin_resting_hand",
        3,
        "Close-up indoor portrait resting the chin lightly on the back of one hand at a table, soft overcast light from the side, wearing a black ribbed-free cotton sweater.",
        "close-up portrait resting chin on hand, side window daylight, black cotton sweater, calm expression",
    ),
    DatasetTemplate(
        "23_gym_casual_mirror",
        3,
        "Casual three-quarter gym mirror selfie standing next to a simple studio wall holding a white smartphone below face level, wearing a plain black sports top and leggings.",
        "gym mirror selfie, white smartphone below face, black sports top, black leggings, flat overhead indoor light",
    ),
    DatasetTemplate(
        "24_windy_outdoor_34",
        3,
        "Candid three-quarter close-up outdoors in brisk daylight with loose hair strands blown slightly across the cheek, wearing a black zip-up fleece, neutral expression.",
        "outdoor candid close-up, breeze moving hair slightly, black zip fleece, overcast daylight, neutral expression",
    ),
    DatasetTemplate(
        "25_fullbody_mirror_standing",
        3,
        "Full-body bedroom mirror selfie standing straight and relaxed holding a white smartphone near chest height, wearing a fitted black top, black mini skirt, and tights.",
        "full-body bedroom mirror selfie, white smartphone at chest height, fitted black top, black skirt, tights, flat indoor light",
    ),
)


def select_templates(dataset_size: str) -> list[DatasetTemplate]:
    """Return templates matching the selected preset string."""
    if dataset_size.startswith("Small"):
        max_tier = 1
    elif dataset_size.startswith("Medium"):
        max_tier = 2
    else:
        max_tier = 3
    return [t for t in DATASET_TEMPLATES if t.tier <= max_tier]
