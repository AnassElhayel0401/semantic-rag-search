"""
Génère un corpus synthétique de ~800 descriptions produits/composants hétérogènes.
Les descriptions proviennent de 8 catégories différentes, avec des variantes de noms
de fournisseurs intentionnelles pour le demo de fuzzy matching.
"""

import json
import random

random.seed(42)

# --- Templates de descriptions par catégorie ---

CATEGORIES = {
    "electronics": {
        "products": [
            "microcontroller", "voltage regulator", "capacitor", "resistor", "MOSFET transistor",
            "Hall effect sensor", "temperature sensor", "pressure sensor", "power relay",
            "DC-DC converter", "signal amplifier", "oscillator crystal", "LCD display module",
            "RF transceiver", "Ethernet controller", "motor driver IC", "optocoupler",
            "current sensor", "EEPROM memory", "real-time clock module",
        ],
        "specs": [
            "operating voltage 3.3V-5V", "low power consumption 2mA idle",
            "industrial grade -40°C to 85°C", "SMD package 0402",
            "high precision ±0.1%", "I2C/SPI interface", "DIN rail mountable",
            "IP67 rated", "EMC compliant CE/UL", "RoHS compliant",
        ],
        "description_tpl": (
            "{product} — {spec1}, {spec2}. "
            "Suitable for industrial automation and embedded control systems. "
            "High reliability MTBF >200,000h. Supplied with calibration certificate."
        ),
    },
    "mechanical": {
        "products": [
            "stainless steel bearing", "pneumatic cylinder", "linear guide rail",
            "ball screw assembly", "flexible coupling", "gear reducer", "servo motor",
            "hydraulic pump", "rotary encoder", "proximity switch", "solenoid valve",
            "conveyor belt module", "pneumatic gripper", "precision shaft collar",
            "timing belt pulley", "roller chain", "angular contact bearing",
            "electromagnetic brake", "torque limiter", "cam follower",
        ],
        "specs": [
            "load capacity 500N", "stroke length 50-300mm", "IP65 protection",
            "precision class P5", "max speed 3000 RPM", "operating pressure 6 bar",
            "tolerance h6/H7", "stainless steel 316L", "hardened and ground",
            "self-lubricating maintenance-free",
        ],
        "description_tpl": (
            "{product} — {spec1}, {spec2}. "
            "Designed for high-cycle industrial applications. "
            "ISO 9001 certified manufacturing. Compatible with standard DIN interfaces."
        ),
    },
    "chemicals": {
        "products": [
            "industrial degreaser", "epoxy adhesive", "thermal interface paste",
            "corrosion inhibitor", "hydraulic fluid", "cutting coolant",
            "anti-seize compound", "flux for soldering", "conformal coating",
            "release agent", "ultrasonic cleaning solution", "passivation solution",
            "rust converter", "lubrication grease", "PCB cleaner spray",
            "heat-resistant sealant", "thread locker", "electrical contact cleaner",
            "mold release wax", "metal surface primer",
        ],
        "specs": [
            "viscosity 150 cSt at 40°C", "flash point >100°C", "pH 7.2-8.0",
            "halogen-free formulation", "VOC <50g/L", "operating temp -20°C to 200°C",
            "biodegradable formula", "REACH compliant", "non-flammable",
            "water-based concentrate 1:20",
        ],
        "description_tpl": (
            "{product} — {spec1}, {spec2}. "
            "Formulated for demanding industrial environments. "
            "REACH/RoHS compliant. SDS documentation available. Bulk quantities on request."
        ),
    },
    "packaging": {
        "products": [
            "corrugated cardboard box", "antistatic bubble wrap", "foam insert",
            "stretch film pallet wrap", "kraft paper tape", "vacuum bag",
            "clamshell blister pack", "foam-in-place packaging system",
            "moisture barrier bag", "static shielding bag", "polystyrene void fill",
            "corner protector", "desiccant sachet", "tamper-evident seal",
            "retort pouch", "biodegradable peanuts", "paper honeycomb pad",
            "heat-shrink sleeve", "polypropylene strapping band", "wood pallet",
        ],
        "specs": [
            "burst strength 200 kPa", "ESD dissipative <10^9 ohm",
            "moisture vapor transmission <1g/m²/day", "recyclable material",
            "load capacity 1000 kg", "temperature range -40°C to 70°C",
            "FDA food-grade approved", "custom printable", "UN certified",
            "biodegradable within 180 days",
        ],
        "description_tpl": (
            "{product} — {spec1}, {spec2}. "
            "Optimized for logistics and warehousing. "
            "Available in standard and custom sizes. FSC-certified materials."
        ),
    },
    "textiles": {
        "products": [
            "flame-retardant workwear fabric", "high-visibility safety vest",
            "cut-resistant glove", "anti-static cleanroom suit", "welder protection apron",
            "chemical-resistant coverall", "impact-absorbing knee pad",
            "heat-resistant glove liner", "abrasion-resistant conveyor belt lining",
            "insulating jacket for pipelines", "safety harness webbing",
            "filter fabric bag", "geotextile membrane", "woven fiberglass tape",
            "Kevlar protective sleeve", "mesh safety net", "dust collection bag",
            "acoustic damping blanket", "silicone rubber gasket sheet",
            "PTFE sealing tape",
        ],
        "specs": [
            "EN ISO 11612 certified", "UPF 50+ UV protection",
            "ANSI/ISEA 105 cut level A6", "ISO 14116 arc flash rated",
            "tensile strength >800N/cm", "elongation at break <10%",
            "wash resistant 50 cycles at 60°C", "breathable moisture-wicking",
            "reflective strips 3M Scotchlite", "OEKO-TEX Standard 100",
        ],
        "description_tpl": (
            "{product} — {spec1}, {spec2}. "
            "Designed for occupational safety compliance. "
            "CE marked. Available in sizes XS to 4XL. Custom embroidery on request."
        ),
    },
    "metals": {
        "products": [
            "aluminum extrusion profile", "stainless steel tube", "copper busbar",
            "titanium fastener set", "steel angle bracket", "brass fitting",
            "zinc-plated threaded rod", "galvanized sheet metal",
            "tool steel plate", "carbon fiber strip", "nickel alloy wire",
            "magnesium casting blank", "tungsten carbide insert",
            "beryllium copper spring", "Inconel 625 pipe", "monel rod",
            "duplex stainless 2205 flange", "grade 5 titanium bar",
            "7075 aluminum billet", "copper-chromium-zirconium alloy",
        ],
        "specs": [
            "tensile strength 400-500 MPa", "hardness 60 HRC",
            "surface finish Ra 0.8 µm", "tolerance ±0.05mm",
            "mill certificate EN 10204 3.1", "passivated per ASTM A967",
            "anodized type II", "conductivity >58 MS/m",
            "corrosion resistance grade C5", "fatigue limit >300 MPa",
        ],
        "description_tpl": (
            "{product} — {spec1}, {spec2}. "
            "Traceability guaranteed with full material certification. "
            "Cut to size available. Minimum order 5 kg. Export packaging included."
        ),
    },
    "plastics": {
        "products": [
            "PEEK machined part", "polycarbonate sheet", "HDPE pipe fitting",
            "nylon gear blank", "PTFE rod stock", "POM sliding pad",
            "acrylic glass panel", "polypropylene tank",
            "UHMW-PE wear strip", "silicone sealing profile",
            "ABS injection molding resin", "PVC rigid pipe",
            "polyurethane foam block", "epoxy resin casting compound",
            "glass-filled nylon housing", "conductive POM compound",
            "fluoropolymer tube", "rubber-to-metal bonded bush",
            "phenolic laminate sheet", "ECTFE-lined pipe spool",
        ],
        "specs": [
            "service temperature -60°C to 260°C", "tensile strength 100 MPa",
            "UL 94 V-0 flame class", "Shore D hardness 75",
            "chemical resistance class A", "UV stabilized outdoor grade",
            "FDA food contact compliant", "dielectric strength 20 kV/mm",
            "dimensional stability ±0.1mm/m", "low friction coefficient 0.1",
        ],
        "description_tpl": (
            "{product} — {spec1}, {spec2}. "
            "Precision machined from extruded stock. "
            "Available as standard size or custom-cut. Datasheet on request."
        ),
    },
    "tools": {
        "products": [
            "torque wrench calibrated", "digital caliper", "micrometer set",
            "laser level", "vibration analyzer", "ultrasonic thickness gauge",
            "thermal imaging camera", "borescope inspection camera",
            "hardness tester portable", "surface roughness tester",
            "pneumatic impact wrench", "hydraulic press 20T",
            "angle grinder 230mm", "TIG welding machine",
            "coordinate measuring probe", "signal generator", "oscilloscope 4-ch",
            "insulation resistance tester", "multimeter TRMS CAT IV",
            "pipe laser alignment system",
        ],
        "specs": [
            "accuracy ±0.001mm", "resolution 0.01mm", "range 0-300 Nm",
            "battery life 8h continuous", "wireless Bluetooth 5.0 data transfer",
            "IP65 dust and water resistant", "ATEX zone 2 certified",
            "NIST traceable calibration", "data logging 100k points",
            "4.3\" color touchscreen display",
        ],
        "description_tpl": (
            "{product} — {spec1}, {spec2}. "
            "For professional maintenance and quality control. "
            "Includes carrying case and calibration certificate. 2-year warranty."
        ),
    },
}

# Fournisseurs avec variantes intentionnelles (pour le demo de fuzzy matching)
SUPPLIERS_WITH_VARIANTS = [
    ["Schneider Electric SA", "Schneider Electric", "Schneider Elec.", "SCHNEIDER ELECTRIC SA"],
    ["Siemens AG", "Siemens", "Siemens GmbH", "SIEMENS AG"],
    ["ABB Ltd", "ABB", "ABB Group", "A.B.B. Ltd"],
    ["Bosch Rexroth", "Bosch Rexroth AG", "BOSCH REXROTH", "Rexroth Bosch"],
    ["SKF Group", "SKF", "SKF AB", "S.K.F."],
    ["Parker Hannifin", "Parker Hannifin Corp.", "Parker", "PARKER HANNIFIN"],
    ["Festo SE", "Festo", "FESTO SE & Co", "Festo GmbH"],
    ["Würth Group", "Wurth", "Würth GmbH", "WURTH GROUP"],
    ["3M Company", "3M", "3M Corp.", "Three-M"],
    ["Henkel AG", "Henkel", "Henkel GmbH", "HENKEL AG"],
    ["Michelin", "Michelin SA", "MICHELIN", "Compagnie Michelin"],
    ["Saint-Gobain", "Saint Gobain", "SAINT-GOBAIN SA", "St. Gobain"],
]

all_suppliers_flat = [v for group in SUPPLIERS_WITH_VARIANTS for v in group]

OTHER_SUPPLIERS = [
    "Legrand SA", "Nexans", "Prysmian Group", "Lapp Group", "Belden Inc.",
    "Phoenix Contact", "Wago", "Molex LLC", "TE Connectivity", "Amphenol",
    "Vishay Intertechnology", "Murata Manufacturing", "TDK Corporation",
    "Bourns Inc.", "Yageo", "Panasonic Industry", "Omron Industrial",
    "Keyence Corporation", "Sick AG", "Balluff GmbH", "Turck",
    "IFM Electronic", "Pepperl+Fuchs", "Banner Engineering", "IDEC Corporation",
]


def make_description(category: str) -> str:
    data = CATEGORIES[category]
    product = random.choice(data["products"])
    specs = random.sample(data["specs"], 2)
    tpl = data["description_tpl"]
    return tpl.format(product=product, spec1=specs[0], spec2=specs[1])


def generate_corpus(n: int = 800) -> list[dict]:
    corpus = []
    categories = list(CATEGORIES.keys())
    cat_counts = {c: 0 for c in categories}

    for i in range(n):
        category = categories[i % len(categories)]
        cat_counts[category] += 1

        # 40% des fournisseurs ont des variantes (pour la demo fuzzy)
        if random.random() < 0.40:
            supplier_group = random.choice(SUPPLIERS_WITH_VARIANTS)
            supplier = random.choice(supplier_group)
        else:
            supplier = random.choice(OTHER_SUPPLIERS)

        description = make_description(category)

        # Générer quelques keywords
        keywords = random.sample(
            description.lower().replace(",", "").replace(".", "").split(),
            min(5, len(description.split()))
        )

        corpus.append({
            "id": i,
            "name": f"[{category.upper()}] Item-{i:04d}",
            "description": description,
            "category": category,
            "supplier": supplier,
            "price_range": random.choice(["<50€", "50-200€", "200-1000€", ">1000€"]),
            "lead_time_days": random.randint(3, 90),
            "keywords": keywords,
        })

    random.shuffle(corpus)
    for i, item in enumerate(corpus):
        item["id"] = i

    return corpus


if __name__ == "__main__":
    corpus = generate_corpus(800)
    with open("data/catalog.json", "w", encoding="utf-8") as f:
        json.dump(corpus, f, ensure_ascii=False, indent=2)

    print(f"Corpus generated: {len(corpus)} entries")
    cat_dist = {}
    for item in corpus:
        cat_dist[item["category"]] = cat_dist.get(item["category"], 0) + 1
    for cat, count in sorted(cat_dist.items()):
        print(f"  {cat:15s}: {count} items")
    print(f"\nSample entry:\n{json.dumps(corpus[0], indent=2, ensure_ascii=False)}")
