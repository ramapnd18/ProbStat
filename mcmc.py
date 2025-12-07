import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation

# --- 1. SETUP GUNUNG (Target Distribution) ---
def target_distribution(x):
    # Gunung Bimodal (Dua Puncak)
    return 0.3 * np.exp(-0.2 * (x - 2)**2) + 0.7 * np.exp(-0.2 * (x + 2)**2)

# --- 2. ALGORITMA MCMC (Diperbanyak jadi 10.000 langkah) ---
def metropolis_hastings(n_iterations=100000):
    samples = []
    current_x = 0
    history_x = []
    
    for i in range(n_iterations):
        history_x.append(current_x)
        # Langkah random
        proposal_x = current_x + np.random.normal(0, 1)
        
        # Hitung probabilitas
        ratio = target_distribution(proposal_x) / target_distribution(current_x)
        acceptance_prob = min(1, ratio)
        
        # Terima / Tolak
        if np.random.rand() < acceptance_prob:
            current_x = proposal_x
            
        samples.append(current_x)
        
    return history_x

# --- 3. PERSIAPAN VISUALISASI ---
# Jalankan simulasi di belakang layar dulu
total_steps = 100000
history = metropolis_hastings(total_steps)

# Setup Plot
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 9))
plt.subplots_adjust(hspace=0.4) 

x_range = np.linspace(-10, 10, 400)
y_raw = target_distribution(x_range)

# --- TRIK NORMALISASI (Agar tinggi garis = tinggi histogram) ---
dx = x_range[1] - x_range[0]
integral = np.sum(y_raw) * dx
y_target_normalized = y_raw / integral  # Ini kuncinya biar pas!

# -- PANEL ATAS: Si Pendaki --
ax1.plot(x_range, y_target_normalized, 'k-', lw=2, label='Target (Gunung)')
ax1.fill_between(x_range, y_target_normalized, color='gray', alpha=0.1)
ax1.set_title("Proses MCMC: Si Pendaki Mencari Puncak")
ax1.set_ylim(0, 0.45) # Disesuaikan
dot, = ax1.plot([], [], 'ro', ms=8, label='Posisi Pendaki')
path, = ax1.plot([], [], 'r-', alpha=0.15, lw=1)
ax1.legend(loc='upper right')

# -- PANEL BAWAH: Hasil Histogram --
ax2.plot(x_range, y_target_normalized, 'k--', lw=1.5, label='Bentuk Target Seharusnya')
ax2.set_title(f"Hasil Akhir: Histogram Menjadi Gunung (N={total_steps})")
ax2.set_ylim(0, 0.45)
ax2.set_xlim(-8, 8)

n_bins = 60
bins = np.linspace(-8, 8, n_bins)
# Inisialisasi histogram
rects = ax2.hist([0], bins, density=True, color='#ff5733', alpha=0.6, label='Sampel MCMC')[2]
ax2.legend(loc='upper right')

text_step = ax1.text(0.02, 0.9, '', transform=ax1.transAxes, fontsize=10, fontweight='bold')

def init():
    return dot, path, text_step, *rects

def update(frame):
    # Kita lompat update biar animasi cepat (makin lama makin cepat)
    # Awal-awal pelan, lama-lama ngebut biar user gak bosen
    speed = 20 if frame < 100 else 100 
    current_idx = frame * speed
    
    if current_idx >= len(history): 
        current_idx = len(history) - 1
        # Stop animasi kalau sudah habis
        ani.event_source.stop()
    
    current_pos = history[current_idx]
    past_data = history[:current_idx+1]
    
    # Update Atas
    dot.set_data([current_pos], [y_target_normalized[np.abs(x_range - current_pos).argmin()]])
    
    # Update Jejak (cuma gambar 200 terakhir biar ringan)
    start_trace = max(0, current_idx - 200)
    trace_x = history[start_trace:current_idx+1]
    # Mapping y manual cepat
    trace_y = []
    for tx in trace_x:
        idx = np.abs(x_range - tx).argmin()
        trace_y.append(y_target_normalized[idx])
    path.set_data(trace_x, trace_y)
    
    # Update Bawah (Histogram)
    if len(past_data) > 10:
        counts, _ = np.histogram(past_data, bins, density=True)
        for rect, count in zip(rects, counts):
            rect.set_height(count)
        
    text_step.set_text(f'Langkah: {current_idx}/{total_steps}')
    
    return dot, path, text_step, *rects

# Interval diperkecil jadi 1ms biar super smooth & cepat
ani = animation.FuncAnimation(fig, update, frames=total_steps//50, init_func=init, blit=False, interval=1)

plt.show()