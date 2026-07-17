import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.colors import SymLogNorm, Normalize

# Mappatura delle 8 azioni -> frecce, basata sull'orientamento FISICO reale
# confermato: row determina l'asse orizzontale (row=0 -> destra, row=6 -> sinistra),
# col determina l'asse verticale (col=0 -> vicino/basso, col=6 -> lontano/alto).
# NON è la convenzione raster standard (dove row=verticale, col=orizzontale) -
# usare quella produrrebbe frecce che puntano nella direzione sbagliata.
ARROWS = {
    0: '→', 1: '↗', 2: '↑', 3: '↖',
    4: '←', 5: '↙', 6: '↓', 7: '↘'
}

def _grid_to_display_xy(row, col, rows):
    """
    Converte coordinate native dell'ambiente (row, col) nelle coordinate
    di visualizzazione (x, y) che rispecchiano l'orientamento fisico reale
    del robot, per essere usate con imshow(..., origin='lower'):
        x = (rows - 1) - row   (row=0 -> destra, row=rows-1 -> sinistra)
        y = col                 (col=0 -> vicino/basso, col=cols-1 -> lontano/alto)
    Usata SIA per la heatmap di sfondo SIA per traiettorie/replay disegnati
    sopra, cosi' che tutto resti coerente e allineato alla stessa cella.
    """
    return (rows - 1) - row, col

def _draw_cell_borders(plot, c, r, is_goal, is_start, is_hit, zorder):
    if is_goal:
        plot.add_patch(plt.Rectangle((c - 0.5, r - 0.5), 1, 1, fill=False, edgecolor='red', linewidth=2.5, zorder=zorder))
    elif is_start:
        plot.add_patch(plt.Rectangle((c - 0.5, r - 0.5), 1, 1, fill=False, edgecolor='green', linewidth=2.5, zorder=zorder))
    elif is_hit:
        # Bordo arancione tratteggiato per gli ostacoli/urti
        plot.add_patch(plt.Rectangle((c - 0.5, r - 0.5), 1, 1, fill=False, edgecolor="#BE9360", linewidth=2.5, linestyle='--', zorder=zorder))

def _write_cell_text(plot, c, r, goal_text, is_start, text_color='black', val=None, arrow=None, zorder=None):
    text_kwargs = {'ha': 'center', 'va': 'center', 'fontsize': 12}
    if zorder is not None:
        text_kwargs['zorder'] = zorder

    # Ora usiamo goal_text ("G1", "G2", ecc) al posto della semplice "G"
    if goal_text:
        plot.text(c, r, goal_text, color='black', fontweight='bold', alpha=0.7, **text_kwargs)
    elif is_start:
        plot.text(c, r, 'S', color='black', fontweight='bold', alpha=0.5, **text_kwargs)

    if arrow is not None:
        plot.text(c, r - 0.18, arrow, ha='center', va='center', fontsize=11, fontweight='bold', color=text_color)
    if val is not None:
        plot.text(c, r + 0.22, f"{val:.3f}", ha='center', va='center', fontsize=7.5, fontweight='bold', color=text_color)
        
def _heatmap(agent, rows, cols, phase_to_plot, snapshot_phase, ax, q_table=None, vmin=None, vmax=None, 
             cmap="Blues", alpha=1.0, show_numbers=False, show_arrows=True, show_cbar=True, hit_cells=None, zorder=1):
    if q_table is None:
        q_table = agent.q_table

    env_u = agent.env.unwrapped
    n_goals = env_u.n_goals
    goal_seq = env_u.goal_sequence
    
    # Determiniamo quanti goal sono attivi in questo snapshot
    n_active = max(1, snapshot_phase)
    active_goals = goal_seq[:n_active]

    # 1. ESTRAZIONE E SOMMA Q-VALUES
    q_phase = np.zeros((rows, cols, 8))
    
    # Se 'tot', sommiamo tutte le Q-table relative alle fasi scoperte finora
    if phase_to_plot == 'tot':
        phases_iter = range(n_active)
    else:
        phases_iter = [phase_to_plot]

    for p in phases_iter:
        for r in range(rows):
            for c in range(cols):
                q_idx = min(p, n_goals - 1)
                s = (r * cols + c) * n_goals + q_idx
                q_phase[r, c] += q_table[s]

    # 2. CALCOLO MAX/MIN E POLICY
    if agent.update_mode in ["std", "std_punish", "relative"]:
        q_vals = np.max(q_phase, axis=2)
        policy = np.argmax(q_phase, axis=2)
        nr = "max"
    else:
        q_vals = np.min(q_phase, axis=2)
        policy = np.argmin(q_phase, axis=2)
        nr = "min"

    # 3. TRASFORMAZIONE FISICA (per l'orientamento reale del robot)
    disp_vals = np.zeros((cols, rows))
    disp_policy = np.zeros((cols, rows), dtype=int)
    for r in range(rows):
        for c in range(cols):
            x, y = _grid_to_display_xy(r, c, rows)
            disp_vals[y, x] = q_vals[r, c]
            disp_policy[y, x] = policy[r, c]

    # 4. DISEGNO DELLA HEATMAP
    min_val = float(q_vals.min()) if vmin is None else vmin
    max_val = float(q_vals.max()) if vmax is None else vmax
    if min_val == max_val: max_val += 1e-5
    mid = (min_val + max_val) / 2

    im = ax.imshow(disp_vals, cmap=cmap, vmin=min_val, vmax=max_val, aspect='equal',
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

    # 5. DISEGNO TESTI, FRECCE E BORDI
    for r in range(rows):
        for c in range(cols):
            x, y = _grid_to_display_xy(r, c, rows)
            val = disp_vals[y, x]
            text_color = 'white' if val > mid else 'black'
            
            is_start = (r == 3 and c == 3)
            goal_text = None
            is_goal = (r, c) in active_goals
            is_hit = (r, c) in hit_rc
            
            if is_goal:
                idx = len(active_goals) - active_goals[::-1].index((r, c))
                goal_text = f"G{idx}"

            # Logica Flag: Decidiamo cosa inviare al render del testo
            disp_val = val if show_numbers else None
            disp_arrow = ARROWS[disp_policy[y, x]] if show_arrows else None
            
            _write_cell_text(ax, x, y, goal_text, is_start, text_color=text_color, val=disp_val, arrow=disp_arrow)

            rect_z = max(zorder + 2, 3)
            _draw_cell_borders(ax, x, y, is_goal, is_start, is_hit, zorder=rect_z)

    ax.set_xticks([])
    ax.set_yticks([])
    return nr

def plot_qvalue_snapshots(agent, path="qvalue_snapshots.svg", show_numbers=False):
    heatmap_cmap = plt.colormaps['Blues']
    env_unwrap = agent.env.unwrapped
    rows, cols = env_unwrap.rows, env_unwrap.cols

    if not hasattr(agent, 'q_snapshots') or not agent.q_snapshots:
        return
    
    snapshots = list(agent.q_snapshots.items())
    snapshots.sort(key=lambda x: x[1][0])

    nrows = len(snapshots)
    # Troviamo la fase massima raggiunta per dimensionare le colonne (1 per Q_tot + X per le fasi)
    max_active_phases = max([max(1, snap_data[2]) for _, snap_data in snapshots])
    ncols = 1 + max_active_phases 

    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 5, nrows * 4.5), squeeze=False,
                             constrained_layout=True, gridspec_kw={'wspace': 0.1, 'hspace': 0.2})
    
    # Valori base per le Q-table individuali
    vmin_base, vmax_base = (0.0, 1.0) if agent.update_mode in ["std", "relative"] else (-1.0, 0.0)
        
    for i, (key, snapshot_data) in enumerate(snapshots):
        ep = snapshot_data[0]
        qtable = snapshot_data[1]
        phase = snapshot_data[2]
        hit_cells = snapshot_data[5] if len(snapshot_data) > 5 else []
        
        n_active = max(1, phase)

        # 1. Colonna 0: Plot Q_TOT (lasciamo vmin/vmax a None per fargli scalare la somma in automatico)
        ax_tot = axes[i, 0]
        nr = _heatmap(agent, rows, cols, 'tot', phase, ax_tot, q_table=qtable, 
                      vmin=None, vmax=None, cmap=heatmap_cmap, show_cbar=False, 
                      hit_cells=hit_cells, show_numbers=show_numbers)
        ax_tot.set_title(f"{key} (Ep {ep})\nQ_TOT", fontsize=14, fontweight='bold', color='darkred')
        
        # 2. Colonne successive: Plot Q1, Q2, ecc.
        for p in range(max_active_phases):
            ax_p = axes[i, p + 1]
            if p < n_active:
                _heatmap(agent, rows, cols, p, phase, ax_p, q_table=qtable, 
                         vmin=vmin_base, vmax=vmax_base, cmap=heatmap_cmap, show_cbar=False, 
                         hit_cells=hit_cells, show_numbers=show_numbers)
                ax_p.set_title(f"Q_{p+1}", fontsize=12, fontweight='bold')
            else:
                ax_p.set_visible(False) # Nasconde il grafico se in questo ep il robot non ci è ancora arrivato

    fig.suptitle(
        f"{nr} Q-value Snapshots  |  episodes={agent.training_eps}\n"
        f"update={agent.update_mode}      replay={agent.replay_mode}",
        fontsize=18, fontweight='bold', y=1.05
    )

    sm = plt.cm.ScalarMappable(cmap=heatmap_cmap, norm=Normalize(vmin=vmin_base, vmax=vmax_base))
    cb = fig.colorbar(sm, ax=axes, location='right', shrink=0.8, aspect=30, pad=0.02)
    cb.set_label("Q value (Q1, Q2...)", rotation=270, labelpad=20, fontsize=10, fontweight='bold')

    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()


def plot_replay_trajectories(agent, path="replay_trajectories.svg", only_one=True):
    heatmap_cmap = plt.colormaps['Greys']
    replay_cmap = plt.colormaps['Blues']
    JITTER_VAL = 0.2

    env_unwrap = agent.env.unwrapped
    rows, cols = env_unwrap.rows, env_unwrap.cols
    n_goals = env_unwrap.n_goals
    
    if not hasattr(agent, 'q_snapshots') or not agent.q_snapshots:
        return
    
    snapshots = list(agent.q_snapshots.items())
    snapshots.sort(key=lambda x: x[1][0])
    
    n = len(snapshots)
    ncols = min(n, 3)
    nrows = (n + ncols - 1) // ncols

    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 6, nrows * 6), squeeze=False,
                             constrained_layout=True, gridspec_kw={'wspace': 0.05, 'hspace': 0.05})
    axes_flat = axes.flatten()
    vmin, vmax = (0.0, 1.0) if agent.update_mode in ["std", "relative"] else (-1.0, 0.0)

    for i, (key, snapshot_data) in enumerate(snapshots):
        # --- FIX: Prendiamo i dati in modo dinamico ---
        ep = snapshot_data[0]
        qtable = snapshot_data[1]
        phase = snapshot_data[2]
        # Se i dati hanno 5 elementi, prendi batches e path, altrimenti usa default vuoti
        batches = snapshot_data[3] if len(snapshot_data) > 3 else []
        agent_path = snapshot_data[4] if len(snapshot_data) > 4 else []
        hit_cells = snapshot_data[5] if len(snapshot_data) > 5 else []
        
        ax = axes_flat[i]

        nr = _heatmap(agent, rows, cols, 'tot', phase, ax, q_table=qtable, 
                      vmin=vmin, vmax=vmax, cmap=heatmap_cmap, alpha=0.8, 
                      show_numbers=False, show_arrows=False, show_cbar=False, hit_cells=hit_cells, zorder=1)
        
        for r in range(rows + 1): ax.axhline(r - 0.5, color="#A1A1A1", lw=1.0, alpha=0.6, zorder=2)
        for c in range(cols + 1): ax.axvline(c - 0.5, color='#A1A1A1', lw=1.0, alpha=0.6, zorder=2)

        # Traccia fisica (viola)
        if len(agent_path) > 1:
            grid_positions = [s // n_goals for s in agent_path]
            rows_list = [gp // cols for gp in grid_positions]
            cols_list = [gp % cols for gp in grid_positions]
            px = [(rows - 1) - r for r in rows_list]
            py = list(cols_list)
            jx = np.array(px, float) + np.random.uniform(-0.1, 0.1, len(px))
            jy = np.array(py, float) + np.random.uniform(-0.1, 0.1, len(py))
            ax.plot(jx, jy, color="#B848DA", alpha=0.7, linewidth=1.5, linestyle='--', zorder=3)

            # 2. Punte di freccia direzionali per OGNI mossa
            for idx in range(len(jx) - 1):
                dx = jx[idx+1] - jx[idx]
                dy = jy[idx+1] - jy[idx]
                
                # Posizioniamo la freccina a metà di ogni segmento
                x_mid = jx[idx] + dx / 2.0
                y_mid = jy[idx] + dy / 2.0
                
                # Calcoliamo l'angolo verso cui si è mosso il robot
                angle = np.degrees(np.arctan2(dy, dx))
                
                # marker=(3, 0, rotazione) stampa un triangolo (punta di freccia) orientato perfettamente
                ax.plot(x_mid, y_mid, marker=(3, 0, angle - 90), markersize=7, color="#B848DA", zorder=4)

            # 3. Casella di PARTENZA: Pallino verde
            ax.plot(jx[0], jy[0], marker='o', markersize=7, color="#B848DA", zorder=5)

            # 4. Casella di ARRIVO: "X" rossa
            ax.plot(jx[-1], jy[-1], marker='X', markersize=7, color="#B848DA", zorder=5)

        # Filtra i replay
        if batches and agent.replay_mode == "backward" and only_one:
            batches = [max(batches, key=len)]
        elif batches and agent.replay_mode in ["dyna", "prioritized_sweeping", "value_iteration"] and only_one:
            batches = [batches[-1]]
        
        node_x = {st: ((rows - 1) - ((st // n_goals) // cols)) + np.random.uniform(-JITTER_VAL, JITTER_VAL) for st in range(agent.state_space)}
        node_y = {st: ((st // n_goals) % cols) + np.random.uniform(-JITTER_VAL, JITTER_VAL) for st in range(agent.state_space)}
        
        # Traccia replay (blu)
        if not isinstance(batches, list):
            batches = []
            
        for batch in batches:
            # Se il batch non è iterabile (es. è un int o None), saltalo
            if not isinstance(batch, (list, tuple)):
                continue
                
            b_len = len(batch)
            if b_len == 0: continue

            if agent.replay_mode in ["dyna", "value_iteration"]:
                for i_b, (s, ns) in enumerate(batch):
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
                
                for i_b, (s, ns) in enumerate(batch):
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
        fontsize=16, fontweight='bold', y=1.05
    )

    for j in range(n, len(axes_flat)): axes_flat[j].set_visible(False)

    sm_q = plt.cm.ScalarMappable(cmap=heatmap_cmap, norm=SymLogNorm(linthresh=0.01, vmin=vmin, vmax=vmax, base=10))
    cb_q = fig.colorbar(sm_q, ax=axes, location='left', shrink=0.8, aspect=30, pad=0.02)
    cb_q.set_label("Background: Q-Value", rotation=90, labelpad=20, fontsize=10, fontweight='bold')

    sm_r = plt.cm.ScalarMappable(cmap=replay_cmap, norm=plt.Normalize(vmin=0, vmax=1))
    cb_r = fig.colorbar(sm_r, ax=axes, location='right', shrink=0.8, aspect=30, pad=0.02)
    cb_r.set_label("Replay Sequence", rotation=270, labelpad=20, fontsize=10, fontweight='bold')

    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)