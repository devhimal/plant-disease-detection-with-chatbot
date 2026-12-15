"""Reference information for every supported plant / disease class.

Content is a general summary based on standard plant-pathology and university
extension guidance. It is educational, NOT a diagnosis or a guaranteed treatment.
Chemical products and rates differ by country and change over time: always follow the
product label and local agricultural extension advice.
"""
import re

DISCLAIMER = ("This information is a general educational summary and the prediction comes from an "
              "image model, so it can be wrong. Confirm the diagnosis with a local agricultural "
              "extension officer or plant clinic before treating, and always follow product labels "
              "and local regulations.")

PLANT_LABELS = {"tomato": "Tomato", "potato": "Potato", "corn": "Corn (Maize)"}

DISEASE_NAMES = {
    "healthy": "Healthy",
    "bacterial_spot": "Bacterial Spot",
    "early_blight": "Early Blight",
    "late_blight": "Late Blight",
    "leaf_mold": "Leaf Mold",
    "septoria_leaf_spot": "Septoria Leaf Spot",
    "spider_mites": "Spider Mites (Two-spotted Spider Mite)",
    "target_spot": "Target Spot",
    "yellow_leaf_curl_virus": "Yellow Leaf Curl Virus",
    "mosaic_virus": "Mosaic Virus",
    "gray_leaf_spot": "Gray Leaf Spot",
    "common_rust": "Common Rust",
    "northern_leaf_blight": "Northern Leaf Blight",
}

# Ordered keyword rules: first match wins (applied to the normalised folder name).
DISEASE_RULES = [
    ("healthy", "healthy"),
    ("yellowleaf", "yellow_leaf_curl_virus"), ("yellow_leaf", "yellow_leaf_curl_virus"),
    ("curl_virus", "yellow_leaf_curl_virus"),
    ("mosaic", "mosaic_virus"),
    ("bacterial_spot", "bacterial_spot"),
    ("early_blight", "early_blight"),
    ("late_blight", "late_blight"),
    ("leaf_mold", "leaf_mold"),
    ("septoria", "septoria_leaf_spot"),
    ("spider_mite", "spider_mites"),
    ("target_spot", "target_spot"),
    ("cercospora", "gray_leaf_spot"), ("gray_leaf", "gray_leaf_spot"),
    ("common_rust", "common_rust"),
    ("northern_leaf_blight", "northern_leaf_blight"),
]


def normalise(name):
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def detect_plant(folder_name):
    n = folder_name.lower()
    if n.startswith("tomato"):
        return "tomato"
    if n.startswith("potato"):
        return "potato"
    if n.startswith("corn") or n.startswith("maize"):
        return "corn"
    return None


def disease_key_from_folder(folder_name):
    n = normalise(folder_name)
    for kw, key in DISEASE_RULES:
        if kw in n:
            return key
    # Unknown class: fall back to the text after the plant prefix.
    rest = re.sub(r"^(tomato|potato|corn|maize)(_maize)?_*", "", n)
    return rest or "unknown"


def disease_display_name(key):
    return DISEASE_NAMES.get(key, key.replace("_", " ").title())


_HEALTHY_PREVENT = [
    "Use certified, disease-free seed or transplants and well-drained soil.",
    "Water at the base of plants and avoid keeping foliage wet for long periods.",
    "Rotate crops, space plants for airflow and remove crop debris after harvest.",
    "Scout fields regularly so problems are found early.",
]
_HEALTHY_MANAGE = [
    "No disease was detected in this image; continue normal care and routine monitoring.",
    "Keep balanced fertilisation and irrigation to limit plant stress.",
    "If symptoms appear later, photograph several affected leaves and consult local extension services.",
]

DISEASE_INFO = {
    # ------------------------------------------------------------- TOMATO
    "tomato:healthy": {
        "symptoms": ["Evenly green leaves without spots, lesions, curling, mottling or webbing."],
        "causes": ["Not applicable - no disease detected."],
        "prevention": _HEALTHY_PREVENT, "management": _HEALTHY_MANAGE},
    "tomato:bacterial_spot": {
        "symptoms": ["Small, water-soaked to dark brown spots on leaves, sometimes with a yellow halo.",
                     "Spots may merge, leaves can yellow and drop.",
                     "Raised, scab-like spots on fruit."],
        "causes": ["Xanthomonas bacteria.",
                   "Spread by splashing water, contaminated seed or transplants, and tools.",
                   "Favoured by warm, wet, humid weather."],
        "prevention": ["Use certified disease-free seed and transplants.",
                       "Rotate away from tomato and pepper for more than one season.",
                       "Use drip irrigation and avoid working among wet plants.",
                       "Disinfect tools and remove infected debris."],
        "management": ["Remove and destroy heavily infected plants or leaves.",
                       "Copper-based products may slow spread when applied preventively according to the label; control is often partial.",
                       "Ask local extension about locally approved products and resistance management."]},
    "tomato:early_blight": {
        "symptoms": ["Dark brown spots with concentric rings ('target' look) on older, lower leaves first.",
                     "Yellowing around lesions and premature leaf drop.",
                     "Dark, sunken lesions on stems or near the fruit stem."],
        "causes": ["Fungus Alternaria solani (and related Alternaria species).",
                   "Survives in crop residue and soil; spread by wind and splashing water.",
                   "Favoured by warm temperatures, alternating wet/dry periods and stressed plants."],
        "prevention": ["Rotate crops and remove plant debris.",
                       "Mulch to reduce soil splash, stake plants and give adequate spacing.",
                       "Water at the base and keep plants well nourished."],
        "management": ["Remove infected lower leaves early.",
                       "Protectant fungicides labelled for tomato can reduce spread; follow label intervals and rotate modes of action.",
                       "Consult local extension for current recommendations."]},
    "tomato:late_blight": {
        "symptoms": ["Large, irregular, water-soaked patches that turn brown to black.",
                     "White fuzzy growth on leaf undersides in humid conditions.",
                     "Firm, brown, greasy-looking lesions on fruit; stems can blacken."],
        "causes": ["Oomycete Phytophthora infestans.",
                   "Wind-borne spores; carried over on infected tubers, volunteers and debris.",
                   "Favoured by cool, wet or foggy weather. It can destroy a crop within days."],
        "prevention": ["Plant resistant varieties where available and use certified seed/transplants.",
                       "Avoid overhead irrigation and improve airflow.",
                       "Destroy volunteer plants and cull piles."],
        "management": ["Act quickly: remove and bag or bury infected plants; do not compost them.",
                       "Preventive protectant fungicides are most effective before infection; follow local disease alerts and label directions.",
                       "Report outbreaks to local extension because nearby potato and tomato crops are at risk."]},
    "tomato:leaf_mold": {
        "symptoms": ["Pale green or yellow spots on upper leaf surfaces.",
                     "Olive-green to brownish velvety mould on the matching underside.",
                     "Leaves curl, wither and drop in severe cases."],
        "causes": ["Fungus Passalora fulva (Cladosporium fulvum).",
                   "Favoured by high humidity (above about 85%) and poor airflow, common in greenhouses and tunnels."],
        "prevention": ["Ventilate and reduce humidity; avoid wetting foliage.",
                       "Space and prune plants for airflow.",
                       "Choose resistant varieties and sanitise structures between crops."],
        "management": ["Remove infected leaves and improve airflow.",
                       "Labelled fungicides can help in severe cases; follow the label and local advice."]},
    "tomato:septoria_leaf_spot": {
        "symptoms": ["Numerous small circular spots with dark borders and grey-white centres.",
                     "Tiny black dots (fruiting bodies) in the spot centres.",
                     "Lower leaves yellow and drop first, exposing fruit to sunscald."],
        "causes": ["Fungus Septoria lycopersici.",
                   "Survives on debris; spread by splashing water and handling wet plants.",
                   "Favoured by warm, wet weather."],
        "prevention": ["Rotate crops for several seasons and remove debris.",
                       "Mulch, stake and water at the base of plants.",
                       "Avoid handling plants when wet."],
        "management": ["Remove affected lower leaves.",
                       "Protectant fungicides labelled for tomato may reduce spread when started early; follow label directions."]},
    "tomato:spider_mites": {
        "symptoms": ["Fine yellow stippling or speckling on leaves, later bronzing.",
                     "Fine webbing on leaf undersides in heavy infestations.",
                     "Leaves dry out and drop."],
        "causes": ["Two-spotted spider mite (Tetranychus urticae), a pest rather than a pathogen.",
                   "Populations build up in hot, dry, dusty conditions and on water-stressed plants.",
                   "Broad-spectrum insecticides can kill natural enemies and worsen outbreaks."],
        "prevention": ["Check leaf undersides regularly.",
                       "Keep plants well watered and reduce dust.",
                       "Conserve natural enemies such as predatory mites; avoid unnecessary broad-spectrum sprays."],
        "management": ["Dislodge mites with a strong water spray.",
                       "Insecticidal soap or horticultural oil can help with good coverage.",
                       "Miticides or predatory-mite releases may be options; follow label and local guidance."]},
    "tomato:target_spot": {
        "symptoms": ["Brown lesions with concentric rings and a yellow halo on leaves.",
                     "Dark sunken spots on stems and fruit.",
                     "Defoliation in severe cases."],
        "causes": ["Fungus Corynespora cassiicola.",
                   "Favoured by warm, humid weather and dense canopies."],
        "prevention": ["Improve airflow through staking, pruning and spacing.",
                       "Rotate crops and remove residues.",
                       "Avoid overhead irrigation."],
        "management": ["Remove infected leaves.",
                       "Labelled fungicides may reduce spread; follow label directions and local advice."]},
    "tomato:yellow_leaf_curl_virus": {
        "symptoms": ["Leaves curl upward and become small with yellow margins.",
                     "Stunted plants, flower drop and poor fruit set."],
        "causes": ["Tomato yellow leaf curl virus (begomovirus).",
                   "Transmitted by the whitefly Bemisia tabaci; not spread by touch or seed in the usual way.",
                   "There is no cure once a plant is infected."],
        "prevention": ["Use resistant or tolerant varieties.",
                       "Use insect-proof nets or screens for nurseries and transplants.",
                       "Control whiteflies and weeds; consider reflective mulches.",
                       "Start with virus-free transplants."],
        "management": ["Remove and destroy infected plants early to reduce the source of virus.",
                       "Manage whitefly populations with an integrated approach (monitoring, traps, labelled products).",
                       "Avoid planting new crops next to heavily infected fields."]},
    "tomato:mosaic_virus": {
        "symptoms": ["Light and dark green mottling (mosaic) on leaves.",
                     "Distorted, narrow or fern-like leaves, stunted growth.",
                     "Uneven fruit ripening or fruit marking."],
        "causes": ["Tomato mosaic virus / related tobamoviruses.",
                   "Very stable; spread by hands, tools, plant contact, contaminated seed and debris.",
                   "There is no cure once a plant is infected."],
        "prevention": ["Use resistant varieties and certified seed.",
                       "Wash hands and disinfect tools and stakes.",
                       "Remove debris and rotate crops; control weeds."],
        "management": ["Remove and destroy infected plants; do not compost them.",
                       "Handle healthy plants before suspected plants.",
                       "Disinfect tools and surfaces between plants."]},
    # ------------------------------------------------------------- POTATO
    "potato:healthy": {
        "symptoms": ["Evenly green foliage without lesions, spots or wilting."],
        "causes": ["Not applicable - no disease detected."],
        "prevention": _HEALTHY_PREVENT, "management": _HEALTHY_MANAGE},
    "potato:early_blight": {
        "symptoms": ["Dark brown spots with concentric rings on older leaves.",
                     "Yellowing around lesions and early leaf death.",
                     "Dark, sunken, dry lesions on tubers in some cases."],
        "causes": ["Fungus Alternaria solani.",
                   "Survives in debris and soil; favoured by warm weather, alternating wet/dry spells and stressed or poorly fertilised plants."],
        "prevention": ["Use certified seed tubers and rotate crops.",
                       "Maintain good fertility and irrigation to reduce plant stress.",
                       "Destroy debris and volunteer plants."],
        "management": ["Protectant fungicides labelled for potato can slow disease when applied on schedule; follow label and local advice.",
                       "Harvest only when tuber skins are set to limit tuber infection."]},
    "potato:late_blight": {
        "symptoms": ["Water-soaked, pale green to brown patches on leaves that expand quickly.",
                     "White fuzzy growth on undersides in humid weather.",
                     "Dark stem lesions; reddish-brown dry rot in tubers."],
        "causes": ["Oomycete Phytophthora infestans.",
                   "Spread by wind-borne spores and infected seed tubers, cull piles and volunteers.",
                   "Favoured by cool, moist weather. It can destroy a crop within days."],
        "prevention": ["Plant certified disease-free seed tubers and resistant varieties where available.",
                       "Destroy cull piles and volunteers; hill soil well to protect tubers.",
                       "Avoid overhead irrigation late in the day."],
        "management": ["Preventive protectant fungicides are most effective before infection; follow local late-blight alerts and label directions.",
                       "If infection is severe, destroying the vines before harvest can reduce tuber infection (ask local extension).",
                       "Do not store tubers from infected fields without checking them carefully."]},
    # ------------------------------------------------------------- CORN
    "corn:healthy": {
        "symptoms": ["Uniform green leaves without lesions, pustules or streaks."],
        "causes": ["Not applicable - no disease detected."],
        "prevention": _HEALTHY_PREVENT, "management": _HEALTHY_MANAGE},
    "corn:gray_leaf_spot": {
        "symptoms": ["Narrow, rectangular, tan to gray lesions running parallel to the leaf veins.",
                     "Starts on lower leaves and moves up; lesions can merge and kill leaves."],
        "causes": ["Fungus Cercospora zeae-maydis (and related species).",
                   "Survives in corn residue; favoured by warm, humid weather, long leaf wetness, continuous corn and reduced tillage."],
        "prevention": ["Plant hybrids with better tolerance.",
                       "Rotate away from corn and manage residue (tillage where appropriate).",
                       "Avoid dense stands and very late planting into high-risk fields."],
        "management": ["In high-risk fields, a labelled foliar fungicide around tasselling may protect yield; follow local extension thresholds and label directions."]},
    "corn:common_rust": {
        "symptoms": ["Small, round to elongated, cinnamon-brown to brick-red powdery pustules on both leaf surfaces.",
                     "Pustules turn dark brown/black as the plant matures."],
        "causes": ["Fungus Puccinia sorghi.",
                   "Spores are wind-borne over long distances; favoured by cool to moderate temperatures and high humidity."],
        "prevention": ["Choose resistant hybrids.",
                       "Plant at the recommended time and scout from early growth stages."],
        "management": ["Often causes limited loss in tolerant hybrids.",
                       "If severe early in the season on susceptible hybrids, a labelled fungicide may be considered; follow local guidance."]},
    "corn:northern_leaf_blight": {
        "symptoms": ["Long, cigar-shaped, gray-green to tan lesions (several centimetres long) on leaves.",
                     "Lesions may merge and blight large leaf areas; dark spores may appear in humid weather."],
        "causes": ["Fungus Exserohilum turcicum.",
                   "Survives in residue; favoured by moderate temperatures, heavy dew and extended leaf wetness."],
        "prevention": ["Use resistant hybrids.",
                       "Rotate crops and manage corn residue.",
                       "Scout fields regularly before and around tasselling."],
        "management": ["Fungicide can help in susceptible hybrids when disease appears before or around tasselling; follow local thresholds, label directions and extension advice."]},
}

GENERIC_INFO = {
    "symptoms": ["No reference entry exists for this class."],
    "causes": ["Unknown."],
    "prevention": ["Use certified seed, rotate crops, avoid wet foliage and keep fields clean."],
    "management": ["Consult a local agricultural extension service for a confirmed diagnosis."],
}


def get_disease_info(plant, disease_key):
    """Return a dict with name, symptoms, causes, prevention, management for a class."""
    plant = plant.lower().split()[0] if plant else ""
    entry = DISEASE_INFO.get(f"{plant}:{disease_key}", GENERIC_INFO)
    return {"plant": PLANT_LABELS.get(plant, plant.title()),
            "disease": disease_display_name(disease_key),
            "healthy": disease_key == "healthy",
            **entry, "disclaimer": DISCLAIMER}
