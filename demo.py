import numpy as np
import matplotlib.pyplot as plt
from typing import List, Tuple
import time

# ============================================================================
# КОМПАКТНАЯ ДЕМОНСТРАЦИЯ ГЕНЕТИЧЕСКОГО АЛГОРИТМА ДЛЯ СТЕГАНОГРАФИИ
# ============================================================================

def compute_local_variance(image: np.ndarray) -> np.ndarray:
    """Вычисление локальной дисперсии (текстурности) изображения."""
    h, w = image.shape
    variance_map = np.zeros((h, w))
    padded = np.pad(image, 1, mode='edge')
    
    for i in range(h):
        for j in range(w):
            window = padded[i:i+3, j:j+3]
            variance_map[i, j] = np.var(window)
    
    return variance_map

def select_candidates_per_block(image: np.ndarray, 
                                block_size: int = 8,
                                candidates_per_block: int = 8) -> List[List[Tuple[int, int]]]:
    """Выбор кандидатов для встраивания в каждом блоке."""
    h, w = image.shape
    variance_map = compute_local_variance(image)
    
    num_blocks_h = w // block_size
    num_blocks_v = h // block_size
    candidates = []
    
    for by in range(num_blocks_v):
        for bx in range(num_blocks_h):
            y_start = by * block_size
            x_start = bx * block_size
            
            block_pixels = []
            for dy in range(block_size):
                for dx in range(block_size):
                    y, x = y_start + dy, x_start + dx
                    if 0 < image[y, x] < 255:
                        block_pixels.append((y, x, variance_map[y, x]))
            
            block_pixels.sort(key=lambda p: p[2], reverse=True)
            block_candidates = [(p[0], p[1]) for p in block_pixels[:candidates_per_block]]
            
            while len(block_candidates) < candidates_per_block:
                dy, dx = np.random.randint(0, block_size, 2)
                y, x = y_start + dy, x_start + dx
                if 0 < image[y, x] < 255 and (y, x) not in block_candidates:
                    block_candidates.append((y, x))
            
            candidates.append(block_candidates)
    
    return candidates

class StegoGeneticAlgorithm:
    """Генетический алгоритм для выбора оптимальных точек встраивания."""
    
    def __init__(self, image: np.ndarray, secret_bits: np.ndarray,
                 block_size: int = 8, candidates_per_block: int = 8,
                 points_per_block: int = 3, population_size: int = 40,
                 generations: int = 50, mutation_rate: float = 0.15):
        
        self.image = image.copy()
        self.h, self.w = image.shape
        self.block_size = block_size
        self.points_per_block = points_per_block
        self.population_size = population_size
        self.generations = generations
        self.mutation_rate = mutation_rate
        
        self.candidates = select_candidates_per_block(image, block_size, candidates_per_block)
        self.num_blocks = len(self.candidates)
        self.candidates_per_block = candidates_per_block
        
        capacity = self.num_blocks * points_per_block
        self.secret_bits = secret_bits[:capacity] if len(secret_bits) > capacity else secret_bits.copy()
        if len(self.secret_bits) < capacity:
            padding = np.random.randint(0, 2, capacity - len(self.secret_bits), dtype=np.uint8)
            self.secret_bits = np.concatenate([self.secret_bits, padding])
        
        self.candidate_variances = []
        for block_candidates in self.candidates:
            block_vars = []
            for y, x in block_candidates:
                window = image[max(0, y-1):min(self.h, y+2), max(0, x-1):min(self.w, x+2)]
                block_vars.append(np.var(window))
            self.candidate_variances.append(block_vars)
    
    def _generate_chromosome(self) -> np.ndarray:
        return np.random.choice(self.candidates_per_block, self.points_per_block, replace=False)
    
    def _crossover(self, p1: np.ndarray, p2: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        if np.random.random() > 0.7 or self.points_per_block < 2:
            return p1.copy(), p2.copy()
        
        point = np.random.randint(1, self.points_per_block)
        c1 = np.concatenate([p1[:point], p2[point:]])
        c2 = np.concatenate([p2[:point], p1[point:]])
        
        c1 = np.unique(c1)
        c2 = np.unique(c2)
        
        while len(c1) < self.points_per_block:
            avail = [i for i in range(self.candidates_per_block) if i not in c1]
            if avail:
                c1 = np.append(c1, np.random.choice(avail))
            else:
                break
        while len(c2) < self.points_per_block:
            avail = [i for i in range(self.candidates_per_block) if i not in c2]
            if avail:
                c2 = np.append(c2, np.random.choice(avail))
            else:
                break
        
        return c1[:self.points_per_block], c2[:self.points_per_block]
    
    def _mutate(self, chromosome: np.ndarray) -> np.ndarray:
        mutated = chromosome.copy()
        for i in range(len(mutated)):
            if np.random.random() < self.mutation_rate:
                avail = [j for j in range(self.candidates_per_block) if j not in mutated]
                if avail:
                    mutated[i] = np.random.choice(avail)
        return mutated
    
    def _fitness(self, chromosome: np.ndarray) -> float:
        total_variance = 0.0
        total_changes = 0
        
        genes = [int(g) for g in chromosome]
        
        for block_idx in range(self.num_blocks):
            for i, gene in enumerate(genes):
                total_variance += self.candidate_variances[block_idx][gene]
                
                y, x = self.candidates[block_idx][gene]
                pixel_val = self.image[y, x]
                bit_pos = block_idx * self.points_per_block + i
                secret_bit = self.secret_bits[bit_pos]
                
                if (pixel_val & 1) != secret_bit:
                    total_changes += 1
        
        avg_variance = total_variance / (self.num_blocks * self.points_per_block)
        change_ratio = total_changes / len(self.secret_bits)
        
        fitness = avg_variance * (1.0 - 0.3 * change_ratio)
        diversity_bonus = len(np.unique(genes)) / self.points_per_block
        fitness *= (0.9 + 0.1 * diversity_bonus)
        
        return fitness
    
    def run(self, verbose: bool = True) -> Tuple[np.ndarray, List[float], List[float]]:
        population = [self._generate_chromosome() for _ in range(self.population_size)]
        
        best_history = []
        avg_history = []
        
        if verbose:
            print("Запуск генетического алгоритма...")
            print(f"Популяция: {self.population_size}, Поколений: {self.generations}")
            print(f"Точек на блок: {self.points_per_block}, Блоков: {self.num_blocks}")
            print("-" * 50)
        
        for gen in range(self.generations):
            fitness_values = np.array([self._fitness(chrom) for chrom in population])
            
            best_fitness = np.max(fitness_values)
            avg_fitness = np.mean(fitness_values)
            best_history.append(best_fitness)
            avg_history.append(avg_fitness)
            
            if verbose and gen % 5 == 0:
                print(f"Поколение {gen:3d}: лучший = {best_fitness:.2f}, средний = {avg_fitness:.2f}")
            
            elite_indices = np.argsort(fitness_values)[-2:]
            elites = [population[i].copy() for i in elite_indices]
            
            selected = []
            for _ in range(self.population_size - 2):
                indices = np.random.choice(self.population_size, 3, replace=False)
                winner_idx = indices[np.argmax(fitness_values[indices])]
                selected.append(population[winner_idx].copy())
            
            next_population = []
            for i in range(0, len(selected), 2):
                if i + 1 < len(selected):
                    c1, c2 = self._crossover(selected[i], selected[i+1])
                    next_population.extend([self._mutate(c1), self._mutate(c2)])
                else:
                    next_population.append(self._mutate(selected[i]))
            
            population = elites + next_population[:self.population_size - 2]
        
        final_fitness = [self._fitness(chrom) for chrom in population]
        best_idx = np.argmax(final_fitness)
        best_chromosome = population[best_idx]
        
        if verbose:
            print("-" * 50)
            print(f"Финал: лучший фитнес = {final_fitness[best_idx]:.2f}")
            print(f"Хромосома: {best_chromosome}")
        
        return best_chromosome, best_history, avg_history
    
    def embed(self, chromosome: np.ndarray) -> np.ndarray:
        stego = self.image.copy()
        genes = [int(g) for g in chromosome]
        
        for block_idx in range(self.num_blocks):
            for i, gene in enumerate(genes):
                y, x = self.candidates[block_idx][gene]
                bit_pos = block_idx * self.points_per_block + i
                stego[y, x] = (stego[y, x] & 0xFE) | self.secret_bits[bit_pos]
        
        return stego
    
    def extract(self, stego_image: np.ndarray, chromosome: np.ndarray) -> np.ndarray:
        extracted = np.zeros(len(self.secret_bits), dtype=np.uint8)
        genes = [int(g) for g in chromosome]
        
        for block_idx in range(self.num_blocks):
            for i, gene in enumerate(genes):
                y, x = self.candidates[block_idx][gene]
                bit_pos = block_idx * self.points_per_block + i
                extracted[bit_pos] = stego_image[y, x] & 1
        
        return extracted

# ============================================================================
# СОЗДАНИЕ ТЕСТОВОГО ИЗОБРАЖЕНИЯ
# ============================================================================

def create_test_image() -> np.ndarray:
    """Создание тестового изображения с разными текстурами."""
    h, w = 128, 128
    img = np.zeros((h, w), dtype=np.uint8)
    
    # Градиентный фон
    for i in range(h):
        for j in range(w):
            img[i, j] = (i + j) % 256
    
    # Текстурная область (шум)
    noise = np.random.randint(0, 30, (40, 40))
    img[20:60, 20:60] = 100 + noise
    
    # Полосы (текстура)
    for i in range(0, 40, 4):
        img[70:90, 30+i:34+i] = 200
    
    # Круг (гладкая область)
    y, x = np.ogrid[:h, :w]
    mask = (x - 100)**2 + (y - 100)**2 < 400
    img[mask] = 150
    
    # Шахматная доска (текстура)
    chess = np.indices((16, 16)).sum(axis=0) % 2
    img[10:26, 90:106] = chess * 200 + 30
    
    return img.astype(np.uint8)

# ============================================================================
# ФУНКЦИИ ДЛЯ СОХРАНЕНИЯ ОТДЕЛЬНЫХ ГРАФИКОВ
# ============================================================================

def save_texture_map(image: np.ndarray, filename: str = "texture_map.png"):
    """Сохранение карты текстурности."""
    variance_map = compute_local_variance(image)
    
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(variance_map, cmap='viridis')
    ax.set_title('Карта текстурности (локальная дисперсия)', fontsize=14, fontweight='bold')
    ax.set_xlabel('X (пиксели)', fontsize=12)
    ax.set_ylabel('Y (пиксели)', fontsize=12)
    
    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label('Дисперсия', fontsize=11)
    
    # Добавляем пояснения
    ax.text(0.02, 0.98, 'Яркие области = высокая текстурность\n(безопасно для встраивания)', 
            transform=ax.transAxes, fontsize=10, verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
    plt.tight_layout()
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Карта текстурности сохранена: {filename}")

def save_embedding_points(original: np.ndarray, stego: np.ndarray, 
                          candidates: List, chromosome: np.ndarray,
                          points_per_block: int, filename: str = "embedding_points.png"):
    """Сохранение точек встраивания и изменённых пикселей."""
    
    # Находим все точки встраивания
    all_points_y, all_points_x = [], []
    genes = [int(g) for g in chromosome]
    for block_idx in range(len(candidates)):
        for gene in genes:
            y, x = candidates[block_idx][gene]
            all_points_y.append(y)
            all_points_x.append(x)
    
    # Находим изменённые пиксели
    diff = np.abs(original.astype(int) - stego.astype(int))
    changed_y, changed_x = np.where(diff > 0)
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # График 1: Все точки встраивания
    axes[0].imshow(original, cmap='gray', vmin=0, vmax=255)
    axes[0].scatter(all_points_x, all_points_y, c='blue', s=8, alpha=0.6, marker='s', label='Точки встраивания')
    axes[0].set_title(f'Точки встраивания (всего {len(all_points_y)})', fontsize=14, fontweight='bold')
    axes[0].set_xlabel('X (пиксели)', fontsize=12)
    axes[0].set_ylabel('Y (пиксели)', fontsize=12)
    axes[0].legend(loc='upper right', fontsize=10)
    
    # График 2: Только изменённые пиксели
    axes[1].imshow(original, cmap='gray', vmin=0, vmax=255)
    axes[1].scatter(changed_x, changed_y, c='red', s=12, alpha=0.8, marker='x', label='Изменённые пиксели')
    axes[1].set_title(f'Изменённые пиксели (всего {len(changed_y)})', fontsize=14, fontweight='bold')
    axes[1].set_xlabel('X (пиксели)', fontsize=12)
    axes[1].set_ylabel('Y (пиксели)', fontsize=12)
    axes[1].legend(loc='upper right', fontsize=10)
    
    # Добавляем статистику
    stats_text = f'Изменено: {len(changed_y)}/{len(all_points_y)} ({100*len(changed_y)/len(all_points_y):.1f}% точек встраивания)'
    fig.text(0.5, 0.02, stats_text, ha='center', fontsize=11, 
             bbox=dict(boxstyle='round', facecolor='lightgray', alpha=0.5))
    
    plt.tight_layout()
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Точки встраивания и изменения сохранены: {filename}")

def save_original_and_stego(original: np.ndarray, stego: np.ndarray, 
                            psnr: float, filename: str = "original_vs_stego.png"):
    """Сохранение исходного и стегоизображения."""
    
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # Исходное изображение
    im1 = axes[0].imshow(original, cmap='gray', vmin=0, vmax=255)
    axes[0].set_title('Исходное изображение', fontsize=14, fontweight='bold')
    axes[0].set_xlabel('X (пиксели)', fontsize=12)
    axes[0].set_ylabel('Y (пиксели)', fontsize=12)
    plt.colorbar(im1, ax=axes[0], fraction=0.046, pad=0.04)
    
    # Стегоизображение
    im2 = axes[1].imshow(stego, cmap='gray', vmin=0, vmax=255)
    axes[1].set_title('Стегоизображение', fontsize=14, fontweight='bold')
    axes[1].set_xlabel('X (пиксели)', fontsize=12)
    axes[1].set_ylabel('Y (пиксели)', fontsize=12)
    plt.colorbar(im2, ax=axes[1], fraction=0.046, pad=0.04)
    
    # Добавляем PSNR
    fig.text(0.5, 0.02, f'PSNR = {psnr:.2f} dB', ha='center', fontsize=12, fontweight='bold',
             bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.7))
    
    plt.tight_layout()
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Исходное и стегоизображение сохранены: {filename}")

def save_fitness_evolution(best_history: List[float], avg_history: List[float], 
                           filename: str = "fitness_evolution.png"):
    """Сохранение графика эволюции фитнес-функции."""
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    generations = range(len(best_history))
    
    ax.plot(generations, best_history, 'b-', linewidth=2.5, label='Лучший фитнес')
    ax.plot(generations, avg_history, 'r--', linewidth=1.5, label='Средний фитнес')
    ax.fill_between(generations, avg_history, best_history, alpha=0.2, color='blue')
    
    ax.set_xlabel('Поколение', fontsize=13)
    ax.set_ylabel('Значение фитнес-функции', fontsize=13)
    ax.set_title('Эволюция фитнес-функции в ходе работы генетического алгоритма', 
                 fontsize=14, fontweight='bold')
    ax.legend(loc='lower right', fontsize=11)
    ax.grid(True, alpha=0.3)
    
    # Добавляем аннотации
    ax.annotate(f'Старт: {best_history[0]:.1f}', 
                xy=(0, best_history[0]), xytext=(5, best_history[0]*0.95),
                fontsize=10, arrowprops=dict(arrowstyle='->', color='gray'))
    ax.annotate(f'Финиш: {best_history[-1]:.1f}', 
                xy=(len(best_history)-1, best_history[-1]), 
                xytext=(len(best_history)-15, best_history[-1]*1.02),
                fontsize=10, arrowprops=dict(arrowstyle='->', color='gray'))
    
    # Статистика в текстовом блоке
    improvement = (best_history[-1] - best_history[0]) / best_history[0] * 100
    stats_text = f'Улучшение: {improvement:.1f}%\nПоколений: {len(best_history)}'
    ax.text(0.02, 0.98, stats_text, transform=ax.transAxes, fontsize=10,
            verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
    plt.tight_layout()
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  ✓ График эволюции фитнеса сохранён: {filename}")

# ============================================================================
# ОСНОВНАЯ ФУНКЦИЯ
# ============================================================================

def demonstrate_algorithm():
    """Полная демонстрация работы алгоритма с сохранением отдельных файлов."""
    print("=" * 70)
    print("ДЕМОНСТРАЦИЯ ГЕНЕТИЧЕСКОГО АЛГОРИТМА ДЛЯ СТЕГАНОГРАФИИ")
    print("=" * 70)
    
    # Создание тестового изображения
    original = create_test_image()
    print(f"\nСоздано тестовое изображение: {original.shape[0]}×{original.shape[1]}")
    
    # Секретное сообщение
    secret_text = "HELLO WORLD!"
    secret_bytes = secret_text.encode('utf-8')
    secret_bits = np.unpackbits(np.array(list(secret_bytes), dtype=np.uint8))
    print(f"Секретное сообщение: '{secret_text}' ({len(secret_bits)} бит)")
    
    # Инициализация ГА
    ga = StegoGeneticAlgorithm(
        image=original,
        secret_bits=secret_bits,
        block_size=8,
        candidates_per_block=8,
        points_per_block=3,
        population_size=30,
        generations=40,
        mutation_rate=0.15
    )
    
    # Запуск
    print()
    best_chrom, best_history, avg_history = ga.run(verbose=True)
    
    # Встраивание
    stego = ga.embed(best_chrom)
    
    # Извлечение
    extracted_bits = ga.extract(stego, best_chrom)
    
    # Проверка корректности
    embedded_bits = ga.secret_bits
    errors = np.sum(extracted_bits != embedded_bits)
    accuracy = 100 * (1 - errors / len(embedded_bits))
    
    # Метрики качества
    diff = np.abs(original.astype(int) - stego.astype(int))
    changed_pixels = np.sum(diff > 0)
    mse = np.mean((original.astype(float) - stego.astype(float)) ** 2)
    psnr = 10 * np.log10(255**2 / mse) if mse > 0 else float('inf')
    
    print("\n" + "=" * 70)
    print("РЕЗУЛЬТАТЫ")
    print("=" * 70)
    print(f"Изменено пикселей: {changed_pixels} из {original.size} ({100*changed_pixels/original.size:.2f}%)")
    print(f"MSE: {mse:.4f}")
    print(f"PSNR: {psnr:.2f} dB")
    print(f"Точность извлечения: {accuracy:.2f}%")
    print(f"Ошибок извлечения: {errors} из {len(embedded_bits)}")
    
    print("\n" + "=" * 70)
    print("СОХРАНЕНИЕ ГРАФИКОВ")
    print("=" * 70)
    
    # Сохраняем отдельные файлы
    save_texture_map(original, "1_texture_map.png")
    save_embedding_points(original, stego, ga.candidates, best_chrom, 
                          ga.points_per_block, "2_embedding_points.png")
    save_original_and_stego(original, stego, psnr, "3_original_vs_stego.png")
    save_fitness_evolution(best_history, avg_history, "4_fitness_evolution.png")
    
    print("\n" + "=" * 70)
    print("Демонстрация завершена!")
    print("=" * 70)
    print("\nСохранённые файлы:")
    print("  1. 1_texture_map.png - карта текстурности изображения")
    print("  2. 2_embedding_points.png - точки встраивания и изменённые пиксели")
    print("  3. 3_original_vs_stego.png - исходное и стегоизображение")
    print("  4. 4_fitness_evolution.png - эволюция фитнес-функции")
    
    return original, stego, best_history, avg_history

# ============================================================================
# ЗАПУСК
# ============================================================================

if __name__ == "__main__":
    # Настройка графиков
    plt.rcParams['font.size'] = 11
    plt.rcParams['figure.figsize'] = (10, 8)
    
    # Основная демонстрация
    original, stego, best_hist, avg_hist = demonstrate_algorithm()
    
    print("\nПрограмма завершена!")
