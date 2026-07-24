import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize, TwoSlopeNorm, LinearSegmentedColormap

# mapping discrete actions
ARROWS = {
    0: '→',
    1: '↗',
    2: '↑',
    3: '↖',
    4: '←',
    5: '↙',
    6: '↓',
    7: '↘'
}

def _grid_to_display_xy(row, col, rows):
    """
    converts environment coords (r, c) into (x, y) ones that mirror
    the real physical orientation of the robot when rendered
        x = (row=0 -> right, row=rows-1 -> left)
        y = (col=0 -> near/bottom, col=cols-1 -> far/top)
    """
    return (rows - 1) - row, col

def _get_global_vmin_vmax(snapshot_data_list):
    """
    computes global vmin/vmax across all q_tables in all snapshots
    """
    all_q = np.array([snap[1] for snap in snapshot_data_list])
    vmin = float(np.min(all_q))
    vmax = float(np.max(all_q))
    
    # Trucco: assicura che lo zero sia sempre "in mezzo"
    vmin = min(vmin, -0.001)
    vmax = max(vmax, 0.001)
    
    return vmin, vmax

def _draw_cell_borders(plot, c, r, is_goal, is_start, is_hit, zorder):

    if is_goal:
        plot.add_patch(plt.Rectangle((c - 0.5, r - 0.5), 1, 1, fill=False, edgecolor='red', linewidth=2.5, zorder=zorder))
    elif is_start:
        plot.add_patch(plt.Rectangle((c - 0.5, r - 0.5), 1, 1, fill=False, edgecolor='green', linewidth=2.5, zorder=zorder))
    elif is_hit:
        plot.add_patch(plt.Rectangle((c - 0.5, r - 0.5), 1, 1, fill=False, edgecolor="#BE9360", linewidth=2.5, linestyle='--', zorder=zorder))

def _write_cell_text(plot, c, r, goal_text, is_start, text_color='black', val=None, arrow=None, zorder=None):

    text_kwargs = {'ha': 'center', 'va': 'center', 'fontsize': 7.5}
    if zorder is not None:
        text_kwargs['zorder'] = zorder

    if goal_text:
        plot.text(c, r, goal_text, fontweight='bold', alpha=0.5,color=text_color, **text_kwargs)
    elif is_start:
        plot.text(c, r, 'S', fontweight='bold', alpha=0.5, color=text_color, **text_kwargs)

    if arrow is not None:
        plot.text(c, r - 0.18, arrow, ha='center', va='center', fontsize=11, fontweight='bold', color=text_color)
    if val is not None:
        plot.text(c, r + 0.22, f"{val:.3f}", ha='center', va='center', fontsize=7.5, fontweight='bold', color=text_color)

def _heatmap(agent, rows, cols, phase_to_plot, snapshot_phase, ax, q_table=None, vmin=None, vmax=None,
             cmap="Blues", alpha=1.0, show_numbers=False, show_arrows=True, show_cbar=True, hit_cells=None, zorder=1):
    """
    extracts and renders q_value heatmaps and greedy policy arrows
    """
    if q_table is None:
        q_table = agent.q_table

    env_u = agent.env.unwrapped
    n_goals = env_u.n_goals
    goal_seq = env_u.goal_sequence

    # how many goals have been discovered by this point in training
    n_active = max(1, snapshot_phase)
    active_goals = goal_seq[:n_active]

    disp_vals = np.zeros((cols, rows))
    disp_policy = np.zeros((cols, rows), dtype=int)

    nr = "max" if agent.update_mode in ["std", "std_punish", "relative"] else "min"

    if phase_to_plot == 'tot':
        # Q_TOT = sum over all discovered phases of that phase's greedy value
        for p in range(n_active):
            q_single_phase = np.zeros((rows, cols, 8))
            for r in range(rows):
                for c in range(cols):
                    q_idx = min(p, n_goals - 1)
                    s = (r * cols + c) * n_goals + q_idx
                    q_single_phase[r, c] = q_table[s]

            # greedy value for this phase only
            if agent.update_mode in ["std", "std_punish", "relative"]:
                q_vals_p = np.max(q_single_phase, axis=2)
            else:
                q_vals_p = np.min(q_single_phase, axis=2)

            # accumulating -> disp_vals ends up as the SUM across phases
            for r in range(rows):
                for c in range(cols):
                    x, y = _grid_to_display_xy(r, c, rows)
                    disp_vals[y, x] += q_vals_p[r, c]

        # no single action is the greedy one for a summed value across
        # phases -> policy arrows don't apply to Q_TOT
        show_arrows = False

    else:
        # single phase -> standard greedy value + policy
        q_phase = np.zeros((rows, cols, 8))
        for r in range(rows):
            for c in range(cols):
                q_idx = min(phase_to_plot, n_goals - 1)
                s = (r * cols + c) * n_goals + q_idx
                q_phase[r, c] = q_table[s]

        if agent.update_mode in ["std", "std_punish", "relative"]:
            q_vals = np.max(q_phase, axis=2)
            policy = np.argmax(q_phase, axis=2)
        else:
            q_vals = np.min(q_phase, axis=2)
            policy = np.argmin(q_phase, axis=2)

        for r in range(rows):
            for c in range(cols):
                x, y = _grid_to_display_xy(r, c, rows)
                disp_vals[y, x] = q_vals[r, c]
                disp_policy[y, x] = policy[r, c]

    min_val = float(disp_vals.min()) if vmin is None else vmin
    max_val = float(disp_vals.max()) if vmax is None else vmax
    if min_val == max_val: max_val += 1e-5

    # division in thirds
    min_val = min(min_val, -0.001)
    max_val = max(max_val, 0.001)
    
    range_span = max_val - min_val
    lower_bound = min_val + (range_span / 3.0)
    upper_bound = max_val - (range_span / 3.0)

    # division in half
    # mid = (min_val + max_val) / 2

    im = ax.imshow(disp_vals, cmap=cmap, norm=TwoSlopeNorm(vmin=min_val, vcenter=0.0, vmax=max_val), aspect='equal',
                        alpha=alpha, zorder=zorder, origin='lower')

    if show_cbar:
        cb = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cb.set_label("Q value", rotation=270, labelpad=15)
        cb.ax.tick_params(labelsize=7)

    hit_rc = []
    if hit_cells:
        for st in hit_cells:
            hr = (st // n_goals) // cols
            hc = (st // n_goals) % cols
            hit_rc.append((hr, hc))

    for r in range(rows):
        for c in range(cols):
            x, y = _grid_to_display_xy(r, c, rows)
            val = disp_vals[y, x]
            # divisdion in thirds
            text_color = 'white' if (val < lower_bound or val > upper_bound) else 'black'
            # division in half
            # text_color = 'white' if val > mid else 'black'

            is_start = (r == 3 and c == 3)
            goal_text = None
            is_goal = (r, c) in active_goals
            is_hit = (r, c) in hit_rc

            if is_goal:
                idx = len(active_goals) - active_goals[::-1].index((r, c))
                goal_text = f"G{idx}"

            disp_val = val if show_numbers else None
            disp_arrow = ARROWS[disp_policy[y, x]] if show_arrows else None

            _write_cell_text(ax, x, y, goal_text, is_start, text_color=text_color, val=disp_val, arrow=disp_arrow)

            rect_z = max(zorder + 2, 3)
            _draw_cell_borders(ax, x, y, is_goal, is_start, is_hit, zorder=rect_z)

    ax.set_xticks([])
    ax.set_yticks([])
    return nr

def plot_qvalue_snapshots(agent, path="qvalue_snapshots.svg", show_numbers=False):
    """
    plots grid snapshots of q_values over training episodes
    """

    heatmap_cmap = plt.colormaps['RdBu']
    env_unwrap = agent.env.unwrapped
    rows, cols = env_unwrap.rows, env_unwrap.cols

    if not hasattr(agent, 'q_snapshots') or not agent.q_snapshots:
        return

    snapshots = list(agent.q_snapshots.items())
    snapshots.sort(key=lambda x: x[1][0])

    nrows = len(snapshots)
    max_active_phases = max([max(1, snap_data[2]) for _, snap_data in snapshots])
    ncols = 1 + max_active_phases

    # global scale for single-phase maps, and the derived Q_TOT scale
    vmin_global, vmax_global = _get_global_vmin_vmax([snap_data for _, snap_data in snapshots])
    vmin_tot = vmin_global * max_active_phases
    vmax_tot = vmax_global * max_active_phases

    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 5, nrows * 4.5), squeeze=False,
                             constrained_layout=True, gridspec_kw={'wspace': 0.1, 'hspace': 0.05})

    for i, (key, snapshot_data) in enumerate(snapshots):
        ep = snapshot_data[0]
        qtable = snapshot_data[1]
        phase = snapshot_data[2]
        hit_cells = snapshot_data[5] if len(snapshot_data) > 5 else []

        n_active = max(1, phase)

        # Q_TOT column -> uses vmin_tot/vmax_tot
        ax_tot = axes[i, 0]
        nr = _heatmap(agent, rows, cols, 'tot', phase, ax_tot, q_table=qtable,
                      vmin=vmin_tot, vmax=vmax_tot, cmap=heatmap_cmap, show_cbar=False,
                      hit_cells=hit_cells, show_numbers=show_numbers)
        ax_tot.set_title(f"{key} (Ep {ep})\nQ_TOT", fontsize=12, fontweight='bold')

        # single-phase columns -> uses vmin_global/vmax_global, same for all
        for p in range(max_active_phases):
            ax_p = axes[i, p + 1]
            if p < n_active:
                _heatmap(agent, rows, cols, p, phase, ax_p, q_table=qtable,
                         vmin=vmin_global, vmax=vmax_global, cmap=heatmap_cmap, show_cbar=False,
                         hit_cells=hit_cells, show_numbers=show_numbers)
                ax_p.set_title(f"Q_{p+1}", fontsize=12, fontweight='bold')
            else:
                # phase not reached yet in this snapshot -> hide the panel
                ax_p.set_visible(False)

    fig.suptitle(
        f"{nr} Q-value Snapshots  |  episodes={agent.training_eps}\n"
        f"update={agent.update_mode}      replay={agent.replay_mode}",
        fontsize=18, fontweight='bold'
    )

    # left colorbar -> Q_TOT (sum across phases, own scale)
    sm_tot = plt.cm.ScalarMappable(cmap=heatmap_cmap, norm=TwoSlopeNorm(vmin=vmin_tot, vcenter=0.0, vmax=vmax_tot))
    cb_tot = fig.colorbar(sm_tot, ax=axes, location='left', shrink=0.8, aspect=30, pad=0.02)
    cb_tot.set_label(f"Q_TOT - sum of greedy value per phase", rotation=90, labelpad=20, fontsize=10, fontweight='bold')

    # right colorbar -> single phases, shared/unified scale across the whole run
    sm = plt.cm.ScalarMappable(cmap=heatmap_cmap, norm=TwoSlopeNorm(vmin=vmin_global, vcenter=0.0, vmax=vmax_global))
    cb = fig.colorbar(sm, ax=axes, location='right', shrink=0.8, aspect=30, pad=0.02)
    cb.set_label("Q_p (single phase) - unified scale across all episodes", rotation=270, labelpad=20, fontsize=10, fontweight='bold')
    

    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()


def plot_replay_trajectories(agent, path="replay_trajectories.svg", only_one=True):
    """
    plots physical agent trajectories and replay buffer sequences over training snapshots
    """
    # from grey to blue
    heatmap_cmap = LinearSegmentedColormap.from_list("GyBu", ["dimgray", "white", "mediumblue"])
    # from red to grey
    # heatmap_cmap = plt.colormaps['RdGy']
    replay_cmap = plt.colormaps['Blues']
    JITTER_VAL = 0.2

    env_unwrap = agent.env.unwrapped
    rows, cols = env_unwrap.rows, env_unwrap.cols
    n_goals = env_unwrap.n_goals

    if not hasattr(agent, 'q_snapshots') or not agent.q_snapshots:
        return

    snapshots = list(agent.q_snapshots.items())
    snapshots.sort(key=lambda x: x[1][0])

    vmin_global, vmax_global = _get_global_vmin_vmax([snap_data for _, snap_data in snapshots])
    max_active_phases = max([max(1, snap_data[2]) for _, snap_data in snapshots])
    vmin_tot = vmin_global * max_active_phases
    vmax_tot = vmax_global * max_active_phases

    n = len(snapshots)
    ncols = min(n, 3)
    nrows = (n + ncols - 1) // ncols

    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 6, nrows * 6), squeeze=False,
                             constrained_layout=True, gridspec_kw={'wspace': 0.05, 'hspace': 0.05})
    axes_flat = axes.flatten()

    for i, (key, snapshot_data) in enumerate(snapshots):
        # dynamically extracting snapshot data
        ep = snapshot_data[0]
        qtable = snapshot_data[1]
        phase = snapshot_data[2]
        batches = snapshot_data[3] if len(snapshot_data) > 3 else []
        agent_path = snapshot_data[4] if len(snapshot_data) > 4 else []
        hit_cells = snapshot_data[5] if len(snapshot_data) > 5 else []

        ax = axes_flat[i]

        nr = _heatmap(agent, rows, cols, 'tot', phase, ax, q_table=qtable,
                      vmin=vmin_tot, vmax=vmax_tot, cmap=heatmap_cmap, alpha=0.8,
                      show_numbers=False, show_arrows=False, show_cbar=False, hit_cells=hit_cells, zorder=1)

        for r in range(rows + 1): ax.axhline(r - 0.5, color="#A1A1A1", lw=1.0, alpha=0.6, zorder=2)
        for c in range(cols + 1): ax.axvline(c - 0.5, color='#A1A1A1', lw=1.0, alpha=0.6, zorder=2)

        # physical trajectory
        if len(agent_path) > 1:
            grid_positions = [s // n_goals for s in agent_path]
            rows_list = [gp // cols for gp in grid_positions]
            cols_list = [gp % cols for gp in grid_positions]
            px = [(rows - 1) - r for r in rows_list]
            py = list(cols_list)
            jx = np.array(px, float) + np.random.uniform(-0.1, 0.1, len(px))
            jy = np.array(py, float) + np.random.uniform(-0.1, 0.1, len(py))
            ax.plot(jx, jy, color="#B848DA", alpha=0.7, linewidth=1.5, linestyle='--', zorder=3)

            # small arrow at the midpoint of each segment
            for idx in range(len(jx) - 1):
                dx = jx[idx+1] - jx[idx]
                dy = jy[idx+1] - jy[idx]

                x_mid = jx[idx] + dx / 2.0
                y_mid = jy[idx] + dy / 2.0

                angle = np.degrees(np.arctan2(dy, dx))

                ax.plot(x_mid, y_mid, marker=(3, 0, angle - 90), markersize=7, color="#B848DA", zorder=4)

            # starting cell marker
            ax.plot(jx[0], jy[0], marker='o', markersize=7, color="#B848DA", zorder=5)

            # final cell marker
            ax.plot(jx[-1], jy[-1], marker='X', markersize=7, color="#B848DA", zorder=5)

        # filtering replay batches
        if batches and agent.replay_mode == "backward" and only_one:
            batches = [max(batches, key=len)]
        elif batches and agent.replay_mode in ["dyna", "prioritized_sweeping", "value_iteration"] and only_one:
            batches = [batches[-1]]

        node_x = {st: ((rows - 1) - ((st // n_goals) // cols)) + np.random.uniform(-JITTER_VAL, JITTER_VAL) for st in range(agent.state_space)}
        node_y = {st: ((st // n_goals) % cols) + np.random.uniform(-JITTER_VAL, JITTER_VAL) for st in range(agent.state_space)}

        # replay trajectories
        if not isinstance(batches, list):
            batches = []

        for batch in batches:
            if not isinstance(batch, (list, tuple)):
                continue

            b_len = len(batch)
            if b_len == 0: continue

            if agent.replay_mode in ["dyna", "value_iteration"]:
                for i_b, (s, ns, a, r) in enumerate(batch):
                    t = i_b / max(b_len - 1, 1)
                    dyna_color = replay_cmap(t)
                    sx, sy = node_x[s], node_y[s]
                    nsx, nsy = node_x[ns], node_y[ns]

                    if s == ns:
                        ax.scatter(sx, sy, s=30, color=dyna_color, alpha=0.8, zorder=5)
                    else:
                        ax.annotate('', xy=(nsx, nsy), xytext=(sx, sy),
                                    arrowprops=dict(arrowstyle="-|>", color=dyna_color, lw=1.8, mutation_scale=9, shrinkA=0, shrinkB=0),
                                    zorder=4)
            else:
                first_s = batch[0][0]
                ax.scatter(node_x[first_s], node_y[first_s], marker='x', s=60, color=replay_cmap(0.0), alpha=1.0, zorder=7, linewidths=2.5)
                lines, line_colors = [], []

                for i_b, (s, ns, a, r) in enumerate(batch):
                    t = i_b / max(b_len - 1, 1)
                    color = replay_cmap(t)
                    sx, sy = node_x[s], node_y[s]
                    nsx, nsy = node_x[ns], node_y[ns]

                    if s != ns:
                        lines.append([(sx, sy), (nsx, nsy)])
                        line_colors.append(color)
                        ax.scatter(nsx, nsy, s=15, c=[color], alpha=1.0, zorder=5)

                if lines:
                    lc = LineCollection(lines, colors=line_colors, alpha=0.8, linewidths=3.0, capstyle='round', zorder=4)
                    ax.add_collection(lc)

        ax.set_title(f"{key}\nEp: {ep} | Phase: {phase}", fontsize=12, fontweight='bold')

    fig.suptitle(
        f"Replay Trajectories  |  episodes={agent.training_eps}\n"
        f"update={agent.update_mode}      replay={agent.replay_mode}",
        fontsize=16, fontweight='bold'
    )

    for j in range(n, len(axes_flat)): axes_flat[j].set_visible(False)

    # left colorbar -> Q_TOT background, same scale/meaning as plot_qvalue_snapshots
    sm_q = plt.cm.ScalarMappable(cmap=heatmap_cmap, norm=TwoSlopeNorm(vmin=vmin_tot, vcenter=0.0, vmax=vmax_tot))    
    cb_q = fig.colorbar(sm_q, ax=axes, location='left', shrink=0.8, aspect=30, pad=0.02)
    cb_q.set_label(f"Background: Q_TOT = sum of greedy value per phase (up to {max_active_phases})",
                   rotation=90, labelpad=20, fontsize=10, fontweight='bold')

    # right colorbar -> position within the replay/trajectory sequence, unrelated to Q values
    sm_r = plt.cm.ScalarMappable(cmap=replay_cmap, norm=Normalize(vmin=0, vmax=1))
    cb_r = fig.colorbar(sm_r, ax=axes, location='right', shrink=0.8, aspect=30, pad=0.02)
    cb_r.set_label("Replay Sequence", rotation=270, labelpad=20, fontsize=10, fontweight='bold')

    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)