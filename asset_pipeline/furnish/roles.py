"""The pools a furnishing role draws from: curated types, and imported assets that measure up to it."""
from math import inf

VARIANTS = {
    "sofa": ["appleseed_sofa", "crestwood_sofa", "hazelwood_sofa", "maplewood_sofa", "whitecliff_sofa", "moline_sofa",
             "appleseed_loveseat", "crestwood_loveseat", "maplewood_loveseat"],
    "coffee_table": ["appleseed_coffee_table", "make_coffee_table", "midtown_coffee_table", "round_coffee_table", "modern_coffee_table"],
    "media_console": ["media_console", "huntliegh_console", "manchester_console", "soulard_console"],
    "armchair": ["yellow_armchair", "crestwood_armchair", "dutchtown_armchair", "hazelwood_armchair", "whitecliff_armchair",
                 "bevo_armchair", "meramec_armchair"],
    "floor_lamp": ["floor_lamp", "brass_floor_lamp", "vintage_floor_lamp"],
    "table_lamp": ["table_lamp", "desk_lamp", "colbert_lamp", "jackson_lamp"],
    "dining_table": ["farmhouse_table", "despere_table", "jennings_table", "dining_table"],
    "dining_chair": ["farmhouse_chair", "despere_chair", "jennings_chair", "sedie_chair"],
    "centrepiece": ["glass_vase", "clay_vase", "succulent_plant", "fruit_stand"],
    "double_bed": ["queen_bed", "oak_queen_bed", "white_queen_bed", "gothic_bed"],
    "single_bed": ["single_bed", "oak_single_bed", "white_single_bed"],
    "nightstand": ["nightstand", "festus_nightstand", "classic_nightstand", "painted_nightstand"],
    "dresser": ["dresser", "gothic_commode", "drawer_cabinet"],
    "bookshelf": ["bookshelf", "dogtown_bookshelf", "ladue_bookshelf"],
    "art": ["painting", "small_painting", "large_painting", "framed_canvas", "portrait_painting"],
    "console": ["media_console", "huntliegh_console", "manchester_console", "soulard_console"],
    "coat_rack": [],
    "mirror": [],
    "towel_rack": [],
    "bin": ["trash_can"],
    "worktop_appliance": [],
    "rug": ["rug"],
    "clock": [],
    "plant": ["potted_plant", "desk_plant"],
    "desk": ["desk"],
    "desk_chair": ["desk_chair"],
    "closet": [],
    "perch": [],
    "cupboard": [],
    "tv": ["wall_tv"],
    "ornament": [],
    "wall_basin": [],
    "ceiling_light": [],
    "bath": [],
    "basin": [],
    "wc": [],
    "shower": [],
    "fridge_unit": [],
    "shelving": ["wire_shelving", "bookshelf", "dogtown_bookshelf", "ladue_bookshelf"],
    "outdoor_table": ["round_coffee_table", "make_coffee_table"],
    "outdoor_chair": ["farmhouse_chair", "sedie_chair"],
    "porch_bench": ["porch_bench"],
}
# Per role: the labels an asset may carry, and its width along a wall, height and depth, in metres
ROLES = {
    "sofa": (("sofa",), (1.2, 3.4), (0.5, 1.2), (0.55, inf)),
    "armchair": (("armchair", "chair"), (0.65, 1.3), (0.55, 1.3), (0.6, inf)),
    "dining_chair": (("chair",), (0.34, 0.75), (0.6, 1.3), (0.36, 0.7)),
    "coffee_table": (("coffee_table", "table"), (0.5, 1.6), (0.28, 0.55), (0.45, inf)),
    "dining_table": (("dining_table", "table"), (0.7, 2.6), (0.66, 0.82), (0.6, inf)),
    "nightstand": (("nightstand", "side_table"), (0.3, 0.8), (0.3, 0.8), (0.25, inf)),
    "dresser": (("dresser",), (0.7, 2.2), (0.6, 1.6), (0.25, inf)),
    "bookshelf": (("shelf",), (0.5, 2.2), (0.6, 2.4), (0.15, inf)),
    "media_console": (("media_console",), (0.8, 2.6), (0.35, 0.8), (0.3, inf)),
    "floor_lamp": (("lamp",), (0.2, 0.8), (1.1, 2.0), (0.1, 0.8)),
    "table_lamp": (("lamp",), (0.12, 0.6), (0.2, 0.75), (0.08, 0.6)),
    "double_bed": (("bed",), (1.35, 2.4), (0.3, 1.6), (1.85, inf)),
    "single_bed": (("bed",), (0.8, 1.34), (0.3, 1.6), (1.85, inf)),
    "art": (("painting",), (0.25, 1.8), (0.25, 1.6), (0, 0.15)),
    "centrepiece": (("vase",), (0.06, 0.45), (0.06, 0.6), (0.04, inf)),
    "console": (("cabinet", "console_table"), (0.5, 1.8), (0.5, 1.3), (0.2, 0.6)),
    "coat_rack": (("coat_hanger",), (0.25, 1.3), (1.1, 2.1), (0.2, 0.7)),
    "mirror": (("mirror",), (0.3, 1.2), (0.4, 1.6), (0, 0.2)),
    "towel_rack": (("towel_rack", "towel_ring", "towel_holder"), (0.15, 1.2), (0.05, 0.9), (0, 0.5)),
    "bin": (("bin", "trash_can"), (0.2, 0.7), (0.3, 1.1), (0.2, 0.7)),
    "worktop_appliance": (("kettle", "toaster", "coffee_machine", "microwave"), (0.15, 0.6), (0.15, 0.55), (0.15, 0.5)),
    "rug": (("rug", "mat"), (0.8, 4.0), (0.0, 0.08), (0.5, 3.5)),
    "clock": (("clock",), (0.15, 0.7), (0.15, 0.7), (0, 0.2)),
    "plant": (("plant", "flowerpot"), (0.2, 1.4), (0.3, 2.2), (0.2, 1.4)),
    "desk": (("desk", "computer_desk", "wall_desk"), (0.9, 2.2), (0.6, 0.85), (0.5, 0.9)),
    "desk_chair": (("office_chair",), (0.4, 0.8), (0.7, 1.4), (0.4, 0.8)),
    "closet": (("wardrobe",), (0.6, 2.6), (1.6, 2.4), (0.4, 0.8)),
    "perch": (("ottoman", "stool", "bench", "chaise"), (0.35, 1.8), (0.3, 0.9), (0.3, 1.0)),
    "bath": (("bathtub",), (1.2, 2.0), (0.4, 1.0), (0.6, 1.0)),
    "basin": (("sink", "basin", "vanity", "sink_cabinet"), (0.35, 1.3), (0.78, 1.05), (0.3, 0.62)),
    "wc": (("toilet",), (0.3, 0.7), (0.5, 0.95), (0.45, 0.9)),
    "shower": (("shower",), (0.7, 1.4), (0.05, 2.35), (0.7, 1.4)),
    "fridge_unit": (("fridge", "refrigerator"), (0.45, 1.0), (1.2, 2.05), (0.5, 0.78)),
    "shelving": (("shelf",), (0.4, 2.0), (0.6, 2.4), (0.15, 0.7)),
    "cupboard": (("cabinet",), (0.4, 1.7), (1.3, 2.4), (0.25, 0.75)),
    "tv": (("tv",), (0.5, 2.2), (0.3, 1.4), (0.0, 0.3)),
    "ornament": (("ornament", "basket", "book", "candle", "bowl", "tray"), (0.05, 0.5), (0.04, 0.5), (0.05, 0.5)),
    "wall_basin": (("sink", "basin", "washbasin"), (0.3, 0.95), (0.1, 0.55), (0.25, 0.68)),
    "ceiling_light": (("ceiling_light",), (0.1, 1.4), (0.05, 1.3), (0.1, 1.4)),
    "outdoor_table": (("outdoor_table",), (0.5, 1.8), (0.35, 0.85), (0.45, inf)),
    "outdoor_chair": (("outdoor_chair",), (0.34, 1.0), (0.4, 1.3), (0.4, inf)),
    "porch_bench": (("outdoor_chair",), (0.9, 2.2), (0.4, 1.0), (0.35, 0.8)),
}


# What a role's pieces must be able to do, because a plug switches them or a scenario reaches for it
NEEDS = {"floor_lamp": "powered", "table_lamp": "powered", "tv": "powered", "plant": "pourable",
         "double_bed": "seat", "single_bed": "seat"}
# Roles whose pool holds nothing flat: a decal, a doormat and a hanging sign are not ornaments to stand up
STOUT = {"ornament"}
STOUT_RATIO = 0.3
# Roles hung on a wall, whose pieces stand off it less than they are tall; one deeper than tall was modelled lying on its back
HUNG = {"art", "mirror", "clock", "tv", "towel_rack"}


def stout(size):
    return min(size) >= max(size) * STOUT_RATIO


def upright(size):
    return size[0] <= size[2]


def within(size, across, up, deep):
    """An asset faces +X, so its depth is x, its width along a wall is y and its height is z."""
    return size and across[0] <= size[1] <= across[1] and up[0] <= size[2] <= up[1] and deep[0] <= size[0] <= deep[1]
