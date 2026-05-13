import matplotlib.pyplot as plt
import matplotlib.lines as mlines
from matplotlib.patches import Polygon
from matplotlib import rcParams
from matplotlib.font_manager import FontProperties
import numpy as np
import torch

_CN_FONT = FontProperties(fname='/home/miioy/rl4co/NotoSansCJKSC-Regular.otf')
rcParams['axes.unicode_minus'] = False

# Floor slab colors: warm gray/beige tone
_FLOOR_TOP_COLOR = "#E8E0D4"
_FLOOR_SIDE_COLOR = "#C4B8A8"
_FLOOR_EDGE_COLOR = "#8C7E6E"
_ELEVATOR_COLOR = "#888888"

_ANGLE_DEG = 30
_Y_SCALE = 0.5
_NODE_PAD = 0.02
_SLAB_SCALE = 1.3  # Slab is 1.3x larger than node coordinate range


def _proj(x, y, z):
    """Isometric projection."""
    rad = np.radians(_ANGLE_DEG)
    sx = (x - y) * np.cos(rad)
    sy = (x + y) * np.sin(rad) * _Y_SCALE + z
    return sx, sy


def _draw_slab(ax, z_offset, thickness=0.05, zorder_base=-5):
    """Draw floor slab with visible thickness."""
    s = _SLAB_SCALE
    o = -(s - 1.0) / 2  # offset to center the slab
    top = [_proj(o, o, z_offset + thickness),
           _proj(o + s, o, z_offset + thickness),
           _proj(o + s, o + s, z_offset + thickness),
           _proj(o, o + s, z_offset + thickness)]
    ax.add_patch(Polygon(top, closed=True, fc=_FLOOR_TOP_COLOR,
                         ec=_FLOOR_EDGE_COLOR, lw=1.3, zorder=zorder_base))

    front = [_proj(o, o + s, z_offset),
             _proj(o + s, o + s, z_offset),
             _proj(o + s, o + s, z_offset + thickness),
             _proj(o, o + s, z_offset + thickness)]
    ax.add_patch(Polygon(front, closed=True, fc=_FLOOR_SIDE_COLOR,
                         ec=_FLOOR_EDGE_COLOR, lw=1.0, zorder=zorder_base - 1))

    right = [_proj(o + s, o, z_offset),
             _proj(o + s, o + s, z_offset),
             _proj(o + s, o + s, z_offset + thickness),
             _proj(o + s, o, z_offset + thickness)]
    ax.add_patch(Polygon(right, closed=True, fc=_FLOOR_SIDE_COLOR,
                         ec=_FLOOR_EDGE_COLOR, lw=1.0, alpha=0.8, zorder=zorder_base - 1))


def render(td, actions=None, ax=None, use_simple_labels=False, show_legend=True, **kwargs):
    """Render MF-PDP with isometric layered view."""
    td = td.detach().cpu()
    if actions is not None:
        actions = actions.detach().cpu()
    if td.batch_size != torch.Size([]):
        td = td[0]

    locs = td["locs"].numpy()
    floor_id_total = td["floor_id_total"].numpy()
    total_nodes = locs.shape[0]

    if "lift_num" in td:
        t = td["lift_num"]
        num_lift = int(t.item()) if t.dim() == 0 else int(t[0].item())
    else:
        num_lift = max(int((floor_id_total == 0).sum()) - 1, 0)

    num_pd_pairs = (total_nodes - 1 - num_lift) // 2
    lift_indices = list(range(1, 1 + num_lift))
    pickup_indices = list(range(1 + num_lift, 1 + num_lift + num_pd_pairs))
    delivery_indices = list(range(1 + num_lift + num_pd_pairs, total_nodes))

    unique_floors = sorted(set(int(f) for f in floor_id_total if f > 0))
    num_floors = len(unique_floors)
    floor_to_idx = {f: i for i, f in enumerate(unique_floors)}
    depot_floor = int(floor_id_total[0])

    thickness = 0.05

    # Compute gap
    rad = np.radians(_ANGLE_DEG)
    s = _SLAB_SCALE
    o = -(s - 1.0) / 2
    max_node_sy = ((o + s) + (o + s)) * np.sin(rad) * _Y_SCALE + thickness
    floor_gap = max_node_sy + 0.10

    floor_z = {f: floor_to_idx[f] * floor_gap for f in unique_floors}

    if ax is None:
        fig, ax = plt.subplots(figsize=(9, 4 + num_floors * 2.2))
    else:
        fig = ax.get_figure()
    ax.set_facecolor("white")

    # Draw slabs
    for f in reversed(unique_floors):
        _draw_slab(ax, floor_z[f], thickness=thickness,
                   zorder_base=-(num_floors - floor_to_idx[f]) - 5)

    def proj_on_floor(x, y, floor_val):
        x_p = _NODE_PAD + x * (1.0 - 2 * _NODE_PAD)
        y_p = _NODE_PAD + y * (1.0 - 2 * _NODE_PAD)
        z = floor_z[floor_val] + thickness
        return _proj(x_p, y_p, z)

    def fz(floor_val):
        return 10 + (num_floors - floor_to_idx[floor_val]) * 5

    def draw_route_edge(px0, py0, px1, py1, zorder):
        """Draw route edge; omit arrowhead for very short projected edges.

        Endpoints are clipped away from node centers to reduce overlap with
        node markers and labels.
        """
        dx, dy = px1 - px0, py1 - py0
        dist = float(np.hypot(dx, dy))
        if dist < 1e-6:
            return
        ux, uy = dx / dist, dy / dist
        clip = min(0.022, dist * 0.25)
        sx, sy = px0 + ux * clip, py0 + uy * clip
        ex, ey = px1 - ux * clip, py1 - uy * clip
        clipped_dist = float(np.hypot(ex - sx, ey - sy))
        if clipped_dist < 0.075:
            ax.plot([sx, ex], [sy, ey], color="#444444", lw=1.3,
                    alpha=0.75, zorder=zorder)
        else:
            ax.annotate("", xy=(ex, ey), xytext=(sx, sy),
                        arrowprops=dict(arrowstyle="-|>", color="#444444",
                                        lw=1.3, mutation_scale=11,
                                        shrinkA=0, shrinkB=0),
                        alpha=0.75, zorder=zorder)

    # Elevator shafts (subtle vertical lines)
    for li in lift_indices:
        x, y = locs[li]
        x_p = _NODE_PAD + x * (1.0 - 2 * _NODE_PAD)
        y_p = _NODE_PAD + y * (1.0 - 2 * _NODE_PAD)
        z_bot = floor_z[unique_floors[0]] + thickness
        z_top = floor_z[unique_floors[-1]] + thickness
        sx_b, sy_b = _proj(x_p, y_p, z_bot)
        sx_t, sy_t = _proj(x_p, y_p, z_top)
        ax.plot([sx_b, sx_t], [sy_b, sy_t],
                ls="--", color=_ELEVATOR_COLOR, lw=1.0, alpha=0.3, zorder=2)

    # Routes
    if actions is not None:
        if actions.dim() == 0:
            actions = actions.unsqueeze(0)
        actions_np = actions.numpy()

        # Pre-process: identify floor transitions via elevator
        # Pattern: node_A(F_x) -> elevator(F0) -> node_B(F_y)
        # We draw: A->elev on F_x, vertical connector, elev->B on F_y
        i = 0
        while i < len(actions_np) - 1:
            idx_from = int(actions_np[i])
            idx_to = int(actions_np[i + 1])
            f_from = int(floor_id_total[idx_from])
            f_to = int(floor_id_total[idx_to])

            if f_from == f_to and f_from != 0:
                # Same floor route
                x0, y0 = locs[idx_from]
                x1, y1 = locs[idx_to]
                px0, py0 = proj_on_floor(x0, y0, f_from)
                px1, py1 = proj_on_floor(x1, y1, f_from)
                draw_route_edge(px0, py0, px1, py1, zorder=fz(f_from) + 3)
                i += 1

            elif f_from != 0 and f_to == 0:
                # Going to elevator: draw dashed line to elevator on departure floor
                x0, y0 = locs[idx_from]
                x_elev, y_elev = locs[idx_to]
                px0, py0 = proj_on_floor(x0, y0, f_from)
                px_e, py_e = proj_on_floor(x_elev, y_elev, f_from)
                draw_route_edge(px0, py0, px_e, py_e, zorder=fz(f_from) + 3)

                # Check if next step goes to a different floor
                if i + 2 < len(actions_np):
                    idx_next = int(actions_np[i + 2])
                    f_next = int(floor_id_total[idx_next])
                    if f_next != 0 and f_next != f_from:
                        # Floor transition is represented in the compressed floor sequence strip.
                        # Keep the spatial view uncluttered by not drawing inter-floor connector lines.
                        pass
                i += 1

            elif f_from == 0 and f_to != 0:
                # Coming from elevator: draw dashed line from elevator to node on arrival floor
                x_elev, y_elev = locs[idx_from]
                x1, y1 = locs[idx_to]
                px_e, py_e = proj_on_floor(x_elev, y_elev, f_to)
                px1, py1 = proj_on_floor(x1, y1, f_to)
                draw_route_edge(px_e, py_e, px1, py1, zorder=fz(f_to) + 3)
                i += 1
            else:
                i += 1

    # Depot
    if depot_floor in floor_to_idx:
        px, py = proj_on_floor(locs[0, 0], locs[0, 1], depot_floor)
        ax.scatter([px], [py], c="red", s=220, marker="*",
                   edgecolors="darkred", linewidths=0.8, zorder=fz(depot_floor) + 4)
        ax.annotate("Depot", (px, py), textcoords="offset points",
                    xytext=(7, -7), ha="left", fontsize=8, fontweight="bold", zorder=99,
                    bbox=dict(boxstyle="round,pad=0.12", facecolor="white",
                              edgecolor="darkred", linewidth=0.6, alpha=0.85))

    # PD nodes
    for i in range(num_pd_pairs):
        pi, di = pickup_indices[i], delivery_indices[i]
        for idx, prefix, marker in [(pi, "P", "^"), (di, "D", "v")]:
            f_val = int(floor_id_total[idx])
            if f_val not in floor_to_idx:
                continue
            x, y = locs[idx]
            px, py = proj_on_floor(x, y, f_val)
            color = "#FF7043" if prefix == "P" else "#42A5F5"
            ax.scatter([px], [py], c=color, s=85, marker=marker,
                       edgecolors="black", linewidths=0.9, zorder=fz(f_val) + 4)
            if not use_simple_labels:
                label = f"{prefix}{i+1}"
                oy = 7 if marker == "^" else -9
                ax.annotate(label, (px, py), textcoords="offset points",
                            xytext=(0, oy), ha="center", fontsize=6.5,
                            fontweight="bold", zorder=fz(f_val) + 5,
                            bbox=dict(boxstyle="round,pad=0.12", facecolor="white",
                                      edgecolor=color, linewidth=0.6, alpha=0.82))

    # Elevator markers on each floor (circles)
    for li in lift_indices:
        x, y = locs[li]
        for f in unique_floors:
            px, py = proj_on_floor(x, y, f)
            ax.scatter([px], [py], c="#666666", s=55, marker="o",
                       edgecolors="#333333", linewidths=0.9, alpha=0.85,
                       zorder=fz(f) + 3)

    # Floor labels (on the right side face of each slab, never overlaps with content)
    for f in unique_floors:
        s = _SLAB_SCALE
        o = -(s - 1.0) / 2
        z = floor_z[f] + thickness * 0.5
        lx, ly = _proj(o + s + 0.05, o, z)
        ax.text(lx, ly, f"{f}层", fontsize=10, fontweight="bold",
                color=_FLOOR_EDGE_COLOR, ha="left", va="center",
                fontproperties=_CN_FONT, zorder=99)

    ax.autoscale_view()
    ax.set_aspect("equal")
    ax.axis("off")
    ax.margins(0.05)

    # Legend
    legend_handles = [
        mlines.Line2D([0], [0], marker="*", color="w", markerfacecolor="red",
                      markeredgecolor="darkred", markersize=11, label="仓库"),
        mlines.Line2D([0], [0], marker="^", color="w", markerfacecolor="#FF7043",
                      markeredgecolor="black", markersize=8, label="取货点"),
        mlines.Line2D([0], [0], marker="v", color="w", markerfacecolor="#42A5F5",
                      markeredgecolor="black", markersize=8, label="配送点"),
        mlines.Line2D([0], [0], marker="o", color="w", markerfacecolor="#666666",
                      markeredgecolor="#333333", markersize=7, label="电梯"),
        mlines.Line2D([0], [0], color="#444444", lw=1.3, alpha=0.75, label="平面路径"),
    ]
    if show_legend:
        ax.legend(handles=legend_handles, loc="lower right", fontsize=8,
                  framealpha=0.9, prop=_CN_FONT)

    return fig


# Floor colors for the sequence strip
_STRIP_FLOOR_COLORS = {1: "#66BB6A", 2: "#FFA726", 3: "#AB47BC", 4: "#29B6F6", 5: "#EF5350"}


def _route_floor_segments(actions, floor_id_total):
    """Compress route into consecutive floor/elevator segments."""
    acts = actions.detach().cpu().numpy() if hasattr(actions, "detach") else actions
    real_acts = []
    for a in acts:
        a = int(a)
        real_acts.append(a)
        if len(real_acts) > 2 and a == int(acts[0]) and int(floor_id_total[a]) != 0:
            break

    floors_seq = [int(floor_id_total[a]) for a in real_acts]
    segments = []
    for f in floors_seq:
        if not segments or segments[-1][0] != f:
            segments.append([f, 1])
        else:
            segments[-1][1] += 1
    return segments, floors_seq


def draw_compressed_floor_strip(ax, actions, floor_id_total, title=None):
    """Draw a compressed floor sequence strip.

    Consecutive visits to the same floor are merged into one segment.
    Segment width is proportional to duration, making floor batching visible.
    """
    segments, floors_seq = _route_floor_segments(actions, floor_id_total)
    total = sum(length for _, length in segments)
    x = 0

    for f, length in segments:
        if f == 0:
            color = "#CCCCCC"
            label = "电梯"
        else:
            color = _STRIP_FLOOR_COLORS.get(f, "#888888")
            label = f"{f}层"

        ax.barh(0, length, left=x, height=0.62, color=color,
                edgecolor="white", linewidth=0.8)

        # Add label only if segment is wide enough
        if length >= 2:
            text = f"{label}×{length}" if f != 0 else f"电梯×{length}"
            ax.text(x + length / 2, 0, text, ha="center", va="center",
                    fontsize=7, color="black", fontproperties=_CN_FONT)
        elif f != 0:
            ax.text(x + length / 2, 0, label, ha="center", va="center",
                    fontsize=7, color="black", fontproperties=_CN_FONT)

        # Segment boundary
        ax.axvline(x=x, color="white", lw=0.8, alpha=0.9)
        x += length

    ax.axvline(x=x, color="white", lw=0.8, alpha=0.9)

    # Mark non-elevator floor changes after compression
    x = 0
    for i in range(1, len(segments)):
        x += segments[i - 1][1]
        prev_f, curr_f = segments[i - 1][0], segments[i][0]
        if prev_f != 0 and curr_f != 0 and prev_f != curr_f:
            ax.axvline(x=x, color="#D32F2F", lw=1.6, alpha=0.75,
                       ymin=0.12, ymax=0.88)

    ax.set_xlim(0, total)
    ax.set_ylim(-0.5, 0.5)
    ax.set_yticks([])
    ax.set_xlabel("访问序列（连续同层访问已合并）", fontsize=8, fontproperties=_CN_FONT)
    ax.tick_params(axis="x", labelsize=6)
    ax.set_frame_on(False)
    if title:
        ax.set_title(title, fontsize=10, fontproperties=_CN_FONT, pad=4)

    return segments, floors_seq



def render_with_strip(td, actions=None, ax=None, use_simple_labels=False, **kwargs):
    """Render MF-PDP isometric view with a floor-sequence strip below.

    The strip shows the temporal sequence of floor visits, making floor
    transitions immediately visible without cluttering the spatial view.
    """
    td_cpu = td.detach().cpu()
    if actions is not None:
        actions_cpu = actions.detach().cpu()
    else:
        actions_cpu = None

    if td_cpu.batch_size != torch.Size([]):
        td_single = td_cpu[0]
    else:
        td_single = td_cpu

    floor_id_total = td_single["floor_id_total"].numpy()

    # Create figure with two subplots: main view + strip
    fig = plt.figure(figsize=(9, 11))
    gs = fig.add_gridspec(2, 1, height_ratios=[5, 1], hspace=0.08)
    ax_main = fig.add_subplot(gs[0])
    ax_strip = fig.add_subplot(gs[1])

    # Render main isometric view
    render(td, actions=actions, ax=ax_main, use_simple_labels=use_simple_labels, **kwargs)

    # Render compressed floor sequence strip
    if actions_cpu is not None:
        draw_compressed_floor_strip(ax_strip, actions_cpu, floor_id_total)

        # Floor color legend for strip
        from matplotlib.patches import Patch
        unique_floors = sorted(set(int(f) for f in floor_id_total if f > 0))
        patches = [Patch(facecolor=_STRIP_FLOOR_COLORS.get(f, "#888"), label=f"{f}层")
                   for f in unique_floors]
        patches.append(Patch(facecolor="#CCCCCC", label="电梯"))
        ax_strip.legend(handles=patches, loc="upper right", fontsize=7,
                        ncol=len(patches), framealpha=0.8, prop=_CN_FONT)

    return fig
