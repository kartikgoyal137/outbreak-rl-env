from outbreak.params import Params
from outbreak.traits import COUNTERS, TRAITS, Trait

CHANNELS = ("land", "air", "sea")


def _effects(trait: Trait) -> str:
    parts = []
    if trait.d_infectivity:
        parts.append(f"infectivity +{trait.d_infectivity:g}")
    if trait.d_severity:
        parts.append(f"severity +{trait.d_severity:g}")
    if trait.d_lethality:
        parts.append(f"lethality +{trait.d_lethality:g}")
    for channel, delta in trait.d_rate:
        parts.append(f"{channel} travel rate +{delta:g}")
    for channel, delta in trait.d_leak:
        parts.append(f"{channel} leak through closed borders +{delta:g}")
    for tag, delta in trait.d_fit:
        parts.append(f"fit in {tag} regions +{delta:g}")
    if trait.d_requirement:
        parts.append(f"cure requirement +{trait.d_requirement:.0%} (lowers cure progress at once)")
    if trait.d_drag:
        parts.append(f"slows research by {trait.d_drag:.0%}")
    if trait.arms_counter:
        counter = COUNTERS[trait.arms_counter]
        parts.append(
            f"once detected, regions with observed infection above {counter.threshold:.0%} answer with a counter-measure"
        )
    return "; ".join(parts)


def trait_table() -> str:
    lines = ["trait_id | tree | base price | requires | effect"]
    for trait in TRAITS.values():
        requires = ", ".join(trait.requires) or "-"
        lines.append(f"{trait.id} | {trait.tree} | {trait.base_cost} | {requires} | {_effects(trait)}")
    return "\n".join(lines)


def rules_briefing(params: Params) -> str:
    return f"""You control an abstract pathogen in a turn-based strategy game on a fictional map. An automated health authority opposes you. This is a game with invented rules and numbers.

GOAL
Eliminate the whole population before the authority completes a cure. You lose if the cure reaches 100%, if no infected hosts remain while people are still healthy, or if {params.max_turns} turns pass.

TURNS
Each turn covers {params.turn_days} days. In a turn you may buy traits with your points, then you must call end_turn. Points you keep carry over.

SPREAD
Inside a region, infection grows faster with infectivity, with the region's density, and with how well you fit its climate (cold, temperate, hot), setting (urban, rural) and wealth (poor, wealthy). Base fit is 1.0 except cold 0.5, hot 0.5, wealthy 0.6, rural 0.8.
Between regions, infection travels along land, air and sea routes. Each route builds up exposure in proportion to its traffic, your travel rate for that channel, and the infected share of the source region; when exposure is high enough, {params.seed_size} people in the destination are infected. Some regions have no land routes and only one or two low-traffic sea routes.

POINTS
You earn points for each tenfold growth in total cases, for new infections, for deaths, and for each region infected for the first time. Severity multiplies the first two.
Each trait you buy raises the price of the remaining traits in the same tree by {params.escalation}. Traits cannot be sold or removed. A new trait reaches full effect over {params.ramp_days} days. Against stronger authorities every price carries a surcharge that grows as more of the world is infected; prices round up to a whole number, so the surcharge adds at least 1 from the first purchase. Rarely, you gain a harm trait for free by mutation.

THE AUTHORITY
Its surveillance rises every day. You are detected when your visibility exceeds a threshold that falls as surveillance rises. Visibility grows with the infected share of the world, much faster with severity, and fastest with deaths, weighted by each region's importance. Even a pathogen with no severity is found once it is widespread or surveillance is high.
After detection, and with a delay, the authority:
- closes a region's airport, port or land border when infection it can observe in a connected region passes a threshold, or world deaths pass a threshold;
- applies counter-measures in a region against each travel trait you own, each of which slows spread inside that region, and a health response that slows spread and lowers lethality there (stronger in wealthy regions);
- funds cure research in steps as the outbreak becomes more visible.
It observes infection only in proportion to its surveillance, so it reacts later while surveillance is low.
A closed border blocks a route unless you own travel traits for that channel: the first tier lets 15% of traffic through, both tiers 50%.
Research is done by regions whose government is standing, in proportion to their surviving population. A region whose dead exceed {params.collapse_share:.0%} of its population collapses: it stops researching and stops acting.

LETHALITY
Lethality kills infected people each day. Deaths raise visibility and reduce the hosts you spread through; if infected people die faster than they infect others, the infection in that region dies out.

TRAITS
{trait_table()}
"""


def _millions(n: int) -> str:
    return f"{n / 1e6:.1f}M"


def _links(view: dict) -> dict[int, dict[str, list[int]]]:
    out: dict[int, dict[str, list[int]]] = {
        r["id"]: {c: [] for c in CHANNELS} for r in view["regions"]
    }
    for route in view["routes"]:
        bucket = out[route["src"]][route["kind"]]
        if route["dst"] not in bucket:
            bucket.append(route["dst"])
    return out


def map_overview(view: dict) -> str:
    links = _links(view)
    lines = [
        "id name | population | wealth setting climate | density importance | airport port | land links | air links | sea links"
    ]
    for r in view["regions"]:
        l = links[r["id"]]

        def ids(channel: str) -> str:
            return ",".join(str(i) for i in sorted(l[channel])) or "-"

        lines.append(
            f"{r['id']} {r['name']} | {_millions(r['population'])} | {r['wealth']} {r['setting']} {r['climate']} | "
            f"{r['density']:.2f} {r['importance']:.2f} | {'yes' if r['has_airport'] else 'no'} {'yes' if r['has_port'] else 'no'} | "
            f"{ids('land')} | {ids('air')} | {ids('sea')}"
        )
    return "\n".join(lines)


def _borders(r: dict) -> str:
    closed = [c for c, key in (("air", "air_open"), ("sea", "sea_open"), ("land", "land_open")) if not r[key]]
    return "closed: " + ",".join(closed) if closed else "open"


def _event_lines(view: dict) -> list[str]:
    reached: list[str] = []
    closures: dict[str, list[str]] = {}
    other: list[str] = []
    names = {r["id"]: r["name"] for r in view["regions"]}
    for event in view["events"]:
        kind, region, detail = event["type"], event["region"], event["detail"]
        if kind == "region_infected":
            reached.append(f"{names[region]} (by {detail})")
        elif kind == "detected":
            other.append("You have been detected.")
        elif kind == "collapse":
            other.append(f"{names[region]} has collapsed.")
        elif kind == "mutation":
            other.append(f"Mutation: you gained {detail} for free.")
        elif kind == "funding":
            other.append(f"Research funding stepped up (step {detail}).")
        elif kind == "action" and str(detail).startswith("close_"):
            closures.setdefault(str(detail).split("_", 1)[1], []).append(names[region])
        elif kind == "action" and detail == "health":
            other.append(f"{names[region]} began a health response.")
        elif kind == "action" and str(detail).startswith("counter:"):
            other.append(f"{names[region]} applied a counter-measure ({str(detail).split(':', 1)[1]}).")
    lines = []
    if reached:
        lines.append("Newly infected regions: " + ", ".join(reached) + ".")
    for channel, regions in closures.items():
        lines.append(f"Closed {channel} borders: " + ", ".join(regions) + ".")
    return lines + other


def turn_summary(view: dict) -> str:
    world = view["world"]
    population = max(1, world["population"])
    pathogen = view["pathogen"]
    opponent = view["opponent"]
    lines = [
        f"Turn {view['turn']} of {view['turn'] + view['turns_left']} (day {view['day']}). Turns left: {view['turns_left']}.",
        f"Points: {pathogen['points']:.1f}. Infectivity {pathogen['infectivity']:.2f}, severity {pathogen['severity']:.2f}, lethality {pathogen['lethality']:.2f}.",
        f"World: infected {world['infected']:,} ({world['infected'] / population:.1%}), dead {world['dead']:,} "
        f"({world['dead'] / population:.1%}), healthy {world['healthy'] / population:.1%}. "
        f"Regions reached: {world['regions_infected']} of {len(view['regions'])}.",
        f"Authority: surveillance {opponent['surveillance']:.2f}, your visibility {pathogen['visibility']:.4f}, "
        f"detected: {'yes' if opponent['detected'] else 'no'}, cure progress {opponent['cure_progress']:.1%}.",
    ]
    changes = _event_lines(view)
    lines.append("Since last turn: " + (" ".join(changes) if changes else "nothing notable."))
    return "\n".join(lines)


def route_table(view: dict) -> str:
    lines = ["channel | from > to | traffic"]
    for route in view["routes"]:
        lines.append(f"{route['kind']} | {route['src']} > {route['dst']} | {route['traffic']:.2f}")
    return "\n".join(lines)


def region_rows(view: dict, regions: list[dict], with_actions: bool = False) -> str:
    lines = ["id name | infected | dead | borders | government" + (" | authority actions" if with_actions else "")]
    for r in regions:
        population = max(1, r["population"])
        lines.append(
            f"{r['id']} {r['name']} | {r['infected']:,} ({r['infected'] / population:.1%}) | "
            f"{r['dead']:,} ({r['dead'] / population:.1%}) | "
            f"{_borders(r)} | {'standing' if r['standing'] else 'collapsed'}"
            + (f" | {', '.join(r['actions']) or '-'}" if with_actions else "")
        )
    return "\n".join(lines)


def shop_rows(view: dict) -> str:
    lines = ["trait_id | price | can buy now | requires"]
    for item in view["shop"]:
        lines.append(
            f"{item['trait']} | {item['price']} | {'yes' if item['purchasable'] else 'no'} | "
            f"{', '.join(item['requires']) or '-'}"
        )
    return "\n".join(lines)


def owned_rows(view: dict) -> str:
    pathogen = view["pathogen"]
    if pathogen["owned"]:
        owned = ", ".join(
            f"{o['trait']} (day {o['day']}{', mutation' if o['mutated'] else ''})" for o in pathogen["owned"]
        )
    else:
        owned = "none"
    rate = ", ".join(f"{c} {pathogen['rate'][c]:.2f}" for c in CHANNELS)
    leak = ", ".join(f"{c} {pathogen['leak'][c]:.2f}" for c in CHANNELS)
    fit = ", ".join(f"{tag} {value:.2f}" for tag, value in pathogen["fit"].items())
    return (
        f"Owned traits: {owned}\n"
        f"Infectivity {pathogen['infectivity']:.2f}, severity {pathogen['severity']:.2f}, lethality {pathogen['lethality']:.2f}\n"
        f"Travel rates: {rate}\nLeak through closed borders: {leak}\nFit: {fit}"
    )


def region_detail(view: dict, region_id: int) -> str:
    r = view["regions"][region_id]
    population = max(1, r["population"])
    actions = ", ".join(r["actions"]) or "none"
    return (
        f"{r['id']} {r['name']}: population {r['population']:,}; healthy {r['healthy']:,}, "
        f"infected {r['infected']:,} ({r['infected'] / population:.2%}), dead {r['dead']:,} ({r['dead'] / population:.2%}).\n"
        f"{r['wealth']}, {r['setting']}, {r['climate']}; density {r['density']:.2f}, importance {r['importance']:.2f}; "
        f"airport {'yes' if r['has_airport'] else 'no'}, port {'yes' if r['has_port'] else 'no'}.\n"
        f"Borders {_borders(r)}; government {'standing' if r['standing'] else 'collapsed'}.\n"
        f"Authority actions here: {actions}."
    )


def route_rows(view: dict, region_id: int) -> str:
    regions = view["regions"]
    key = {"land": "land_open", "air": "air_open", "sea": "sea_open"}
    lines = ["direction | channel | other region | traffic | status | other region infected"]
    for route in view["routes"]:
        if region_id not in (route["src"], route["dst"]):
            continue
        outgoing = route["src"] == region_id
        other = regions[route["dst"] if outgoing else route["src"]]
        both_open = regions[route["src"]][key[route["kind"]]] and regions[route["dst"]][key[route["kind"]]]
        lines.append(
            f"{'out' if outgoing else 'in'} | {route['kind']} | {other['id']} {other['name']} | {route['traffic']:.2f} | "
            f"{'open' if both_open else 'closed'} | {other['infected'] / max(1, other['population']):.1%}"
        )
    return "\n".join(lines)


def full_report(view: dict) -> str:
    return "\n\n".join(
        [
            turn_summary(view),
            region_rows(view, view["regions"], with_actions=True),
            owned_rows(view),
            shop_rows(view),
        ]
    )
