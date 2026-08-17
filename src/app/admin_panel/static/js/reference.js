/**
 * The fixed lists the pickers offer.
 *
 * Deliberately a snapshot, not a live read of data/kb_sources/: those documents
 * get replaced and re-ingested, and the admin panel must keep working when they
 * do. Anything missing here can still be typed in by hand, so the list going
 * stale is an inconvenience, never a blocker.
 *
 * Tracks were taken from Tracks_Merged-V2.json (program "9 Months").
 */

/** Branch locations, grouped for the dropdown. */
export const BRANCH_OPTIONS = [
  {
    group: "ITI locations",
    options: [
      "Smart Village",
      "New Capital",
      "Cairo University",
      "Mansoura",
      "Tanta",
      "Zagazig",
      "Banha",
      "Damanhour",
      "Al Arish",
    ],
  },
  {
    // Cairo and Giza are intentionally absent: ITI names those branches after
    // the campus (Smart Village, New Capital, Cairo University) instead.
    group: "Governorates",
    options: [
      "Alexandria",
      "Aswan",
      "Assiut",
      "Beheira",
      "Beni Suef",
      "Dakahlia",
      "Damietta",
      "Fayoum",
      "Gharbia",
      "Ismailia",
      "Kafr El Sheikh",
      "Luxor",
      "Matrouh",
      "Menofia",
      "Minya",
      "New Valley",
      "North Sinai",
      "Port Said",
      "Qalyubia",
      "Qena",
      "Red Sea",
      "Sharqia",
      "Sohag",
      "South Sinai",
      "Suez",
    ],
  },
];

/**
 * Tracks, grouped by the categories the knowledge base uses.
 *
 * "Architecture Design and Visualization" genuinely appears under two
 * categories in the source, so it is listed twice here as well.
 */
export const TRACK_OPTIONS = [
  {
    group: "AI-Driven Software Testing & Validation",
    options: ["AI-Driven Software Testing & Quality Assurance"],
  },
  {
    group: "Cognitive Computing and Artificial Intelligence",
    options: ["AI and Machine Learning"],
  },
  {
    group: "Information Systems",
    options: [
      "Architecture Design and Visualization",
      "AEC Informatics",
      "Data Management",
      "Data Science",
      "ERP Consulting",
      "Geospatial Technologies (GIS)",
    ],
  },
  {
    group: "Content Developments",
    options: [
      "Architecture Design and Visualization",
      "Furniture Design and Visualization",
      "CG Technical Director",
      "3D Animation",
      "3D Generalist",
      "2D Animation and Motion Graphics",
      "VFX Compositing",
      "Game Art",
      "Game Programming",
    ],
  },
  {
    group: "Cyber Security, Cloud, and Infrastructure Services",
    options: ["Cloud Architecture", "Cyber Security", "System Administration"],
  },
  {
    group: "Industrial Training",
    options: [
      "Digital IC Design",
      "Industrial Automation",
      "Telco-Cloud Engineering",
      "Embedded & Edge Architectures",
    ],
  },
  {
    group: "Software Engineering & Agentic AI Development",
    options: [
      "Cloud Platform Development - With AI-Assisted Operations",
      ".NET",
      "Cross Platform Mobile App Development with AI Integration",
      "Full-Stack Web Solutions Development & UI Engineering with AI Integration",
      "Java Enterprise & Cloud Native Development with AI Integration",
      "Native Mobile Applications Development with AI Integration",
      "Open-Source Full-Stack Web Development with AI Integration",
      "Telecom Software Development with AI Integration",
    ],
  },
];

/** How a program can be delivered. */
export const DELIVERY_MODES = ["Online", "On-site", "Blended"];

/**
 * Fills a <select> from grouped options, skipping any already used elsewhere.
 * `keep` is the value currently selected, which must stay selectable.
 */
export function fillSelect(select, groups, { placeholder, taken = [], keep = "" } = {}) {
  select.replaceChildren();

  if (placeholder !== undefined) {
    const option = document.createElement("option");
    option.value = "";
    option.textContent = placeholder;
    select.append(option);
  }

  for (const { group, options } of groups) {
    const available = options.filter((value) => value === keep || !taken.includes(value));
    if (available.length === 0) continue;

    // A group without a name is a flat list -- no <optgroup> wrapper.
    const parent = group ? document.createElement("optgroup") : select;
    if (group) parent.label = group;

    for (const value of available) {
      const option = document.createElement("option");
      option.value = value;
      option.textContent = value;
      parent.append(option);
    }

    if (group) select.append(parent);
  }

  select.value = keep;

  // A stored value that is not on the list would leave the select on "", and
  // saving would then wipe it without anyone choosing to. Keep it selectable.
  if (keep && select.value !== keep) {
    const option = document.createElement("option");
    option.value = keep;
    option.textContent = keep;
    select.append(option);
    select.value = keep;
  }
}
