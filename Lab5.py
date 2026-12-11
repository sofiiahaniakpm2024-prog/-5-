import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm, chi2

# Вихідні дані (Варіант № 9, n = 83)
data = [
    6.0, 6.1, 6.4, 6.6, 6.0, 5.4, 5.7, 6.2, 6.1, 5.9, 5.4,
    5.4, 6.4, 6.0, 5.4, 6.3, 6.4, 6.1, 5.8, 6.5, 5.9, 6.3,
    5.5, 6.5, 5.5, 6.5, 5.7, 6.5, 5.9, 6.1, 6.4, 6.4, 5.7,
    6.5, 5.9, 6.4, 5.5, 6.0, 5.9, 6.3, 6.0, 6.3, 5.7, 6.5,
    5.9, 5.4, 5.9, 6.4, 5.8, 6.2, 5.9, 6.3, 5.5, 6.1, 6.4,
    6.5, 6.4, 6.3, 5.8, 6.4, 6.4, 5.7, 6.3, 5.4, 5.5, 6.2,
    5.8, 5.9, 6.3, 5.5, 6.4, 5.8, 6.2, 6.6, 5.5, 5.6, 5.6,
    5.6, 6.5, 6.5, 5.5, 5.8, 6.4
]

n = len(data)
alpha = 0.01

# 1. Групування за Стерджесом
x_min, x_max = min(data), max(data)
R = round(x_max - x_min, 4)
K = round(1 + 3.322 * np.log10(n))
h = 0.2
bins = np.arange(5.4, 6.8 + 0.01, h)
n_i, _ = np.histogram(data, bins=bins)
x_i = (bins[:-1] + bins[1:]) / 2

# 2. Числові характеристики
x_mean = np.sum(n_i * x_i) / n
D_v = np.sum(n_i * (x_i ** 2)) / n - x_mean ** 2
sigma_v = np.sqrt(D_v)

# 3. Теоретичні частоти
z1 = np.concatenate(([-np.inf], (bins[1:-1] - x_mean) / sigma_v))
z2 = np.concatenate(((bins[1:-1] - x_mean) / sigma_v, [np.inf]))
phi_1 = norm.cdf(z1) - 0.5
phi_2 = norm.cdf(z2) - 0.5
p_i = phi_2 - phi_1
n_theor = n * p_i

# 4. Критерій Пірсона
chi2_obs = np.sum(((n_i - n_theor) ** 2) / n_theor)
s = len(n_i)
k = s - 3
chi2_crit = chi2.ppf(1 - alpha, df=k)

print(f"n = {n}, R = {R}, K = {K}, h = {h}")
print(f"x_середнє = {x_mean:.4f}, D_в = {D_v:.4f}, sigma_в = {sigma_v:.4f}")
print(f"chi2_спост = {chi2_obs:.4f}, k = {k}, chi2_кр = {chi2_crit:.3f}")
print("Висновок:", "відхилити H0" if chi2_obs > chi2_crit else "прийняти H0")

# 5. Побудова діаграми
labels = [f"{bins[i]:.1f}–{bins[i+1]:.1f}" for i in range(len(bins)-1)]
x = np.arange(len(labels))
width = 0.38

fig, ax = plt.subplots(figsize=(9, 4.8))
rects1 = ax.bar(x - width/2, n_i, width, label=r'спостережувані частоти $n_i$', color='#9ecae1', edgecolor='#3182bd')
rects2 = ax.bar(x + width/2, n_theor, width, label=r"теоретичні частоти $n_i'$", color='none', edgecolor='#a65628', hatch='///', linewidth=1.5)
ax.plot(x + width/2, n_theor, color='#a65628', marker='o', linewidth=1.5)

ax.set_xlabel('інтервали значень, хв')
ax.set_ylabel('частота')
ax.set_title('Спостережувані та теоретичні частоти (Варіант № 9)')
ax.set_xticks(x)
ax.set_xticklabels(labels)
ax.set_ylim(0, 26)
ax.grid(axis='y', linestyle='-', alpha=0.4)
ax.legend()

for rect in rects1:
    h_val = rect.get_height()
    ax.annotate(f'{int(h_val)}', xy=(rect.get_x() + rect.get_width()/2, h_val),
                xytext=(0, 3), textcoords="offset points", ha='center', va='bottom', color='#3182bd', fontsize=9)
for rect in rects2:
    h_val = rect.get_height()
    ax.annotate(f'{h_val:.1f}', xy=(rect.get_x() + rect.get_width()/2, h_val),
                xytext=(0, 3), textcoords="offset points", ha='center', va='bottom', color='#a65628', fontsize=9)

plt.tight_layout()
plt.show()
