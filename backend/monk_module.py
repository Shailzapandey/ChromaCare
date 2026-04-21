import math

# Official Monk Skin Tone (MST) Scale Hex Codes
MST_SCALE = {
    "MST 01": "f6ede4",
    "MST 02": "f3e7db",
    "MST 03": "f7ead0",
    "MST 04": "eadaba",
    "MST 05": "d7bd96",
    "MST 06": "a07e56",
    "MST 07": "825c43",
    "MST 08": "604134",
    "MST 09": "3a312a",
    "MST 10": "292420"
}


def hex_to_rgb(hex_code):
    hex_code = hex_code.lstrip('#')
    return tuple(int(hex_code[i:i+2], 16) for i in (0, 2, 4))


def get_monk_category(user_hex):
    """Matches the user's hex to the closest Monk Skin Tone category."""
    user_rgb = hex_to_rgb(user_hex)
    best_match = None
    min_dist = float('inf')

    for label, mst_hex in MST_SCALE.items():
        mst_rgb = hex_to_rgb(mst_hex)
        dist = math.sqrt(sum((a - b) ** 2 for a, b in zip(user_rgb, mst_rgb)))

        if dist < min_dist:
            min_dist = dist
            best_match = label

    # pyright: ignore[reportArgumentType]
    return best_match, f"#{MST_SCALE[best_match]}"  # type: ignore
