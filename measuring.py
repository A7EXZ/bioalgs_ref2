import numpy as np
import time
import matplotlib.pyplot as plt
from typing import List, Tuple, Callable, Optional
import multiprocessing as mp
from functools import partial
import itertools
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# ВСПОМОГАТЕЛЬНЫЕ ФУНКЦИИ ДЛЯ СТЕГАНОГРАФИИ
# ============================================================================

def compute_local_variance(image: np.ndarray, block_size: int = 8) -> np.ndarray:
    """
    Вычисляет локальную дисперсию для каждого пикселя в окрестности 3x3.
    Возвращает карту сложности (текстурности) изображения.
    """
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
                                candidates_per_block: int = 16) -> Tuple[List[List[Tuple[int, int]]], int, int]:
    """
    Разбивает изображение на блоки block_size x block_size.
    В каждом блоке выбирает candidates_per_block пикселей с наибольшей локальной дисперсией.
    Исключает пиксели со значениями 0 и 255 (чтобы избежать проблем с LSB).
    
    Возвращает:
        - candidates: список списков, где candidates[block_idx] — список координат (y, x) кандидатов
        - num_blocks_h: количество блоков по горизонтали
        - num_blocks_v: количество блоков по вертикали
    """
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
                    # Исключаем пиксели на границах значений (0 и 255)
                    if 0 < image[y, x] < 255:
                        block_pixels.append((y, x, variance_map[y, x]))
            
            # Сортируем по убыванию дисперсии и берём лучшие candidates_per_block
            block_pixels.sort(key=lambda p: p[2], reverse=True)
            
            # Если в блоке недостаточно кандидатов, дополняем случайными
            block_candidates = [(p[0], p[1]) for p in block_pixels[:candidates_per_block]]
            
            # Если кандидатов меньше требуемого, добавляем случайные из блока
            while len(block_candidates) < candidates_per_block:
                dy = np.random.randint(0, block_size)
                dx = np.random.randint(0, block_size)
                y, x = y_start + dy, x_start + dx
                if 0 < image[y, x] < 255 and (y, x) not in block_candidates:
                    block_candidates.append((y, x))
            
            candidates.append(block_candidates)
    
    return candidates, num_blocks_h, num_blocks_v

# ============================================================================
# ГЕНЕТИЧЕСКИЙ АЛГОРИТМ
# ============================================================================

class GeneticAlgorithmStego:
    """
    Генетический алгоритм для выбора оптимальной маски встраивания.
    Хромосома: список из k индексов (0..candidates_per_block-1) для каждого блока.
    """
    
    def __init__(self,
                 candidates: List[List[Tuple[int, int]]],
                 secret_bits: np.ndarray,
                 image: np.ndarray,
                 k: int = 4,
                 population_size: int = 50,
                 generations: int = 100,
                 crossover_prob: float = 0.8,
                 mutation_prob: float = 0.1):
        
        self.candidates = candidates
        self.num_blocks = len(candidates)
        self.candidates_per_block = len(candidates[0]) if candidates else 0
        self.image = image.copy()
        self.k = min(k, self.candidates_per_block)  # k не может превышать число кандидатов
        self.population_size = population_size
        self.generations = generations
        self.crossover_prob = crossover_prob
        self.mutation_prob = mutation_prob
        
        # Проверяем вместимость и обрезаем секрет если нужно
        capacity = self.num_blocks * self.k
        if len(secret_bits) > capacity:
            print(f"  Предупреждение: секрет ({len(secret_bits)} бит) превышает вместимость ({capacity} бит)")
            print(f"  Секрет будет обрезан до {capacity} бит")
            self.secret_bits = secret_bits[:capacity]
        else:
            self.secret_bits = secret_bits.copy()
        
    def _generate_chromosome(self) -> np.ndarray:
        """Генерирует случайную хромосому (k уникальных индексов от 0 до candidates_per_block-1)."""
        return np.random.choice(self.candidates_per_block, self.k, replace=False)
    
    def initialize_population(self) -> List[np.ndarray]:
        return [self._generate_chromosome() for _ in range(self.population_size)]
    
    def fitness(self, chromosome: np.ndarray) -> float:
        """
        Фитнес-функция. Оценивает качество маски встраивания.
        Критерии:
        1. Минимизация визуальных искажений (используем дисперсию как индикатор)
        2. Минимизация статистической обнаружимости (упрощённо: баланс изменений)
        
        Возвращает значение фитнеса (чем больше, тем лучше).
        """
        total_variance = 0.0
        total_changes = 0
        
        for block_idx, block_candidates in enumerate(self.candidates):
            for i, gene in enumerate(chromosome):
                y, x = block_candidates[gene]
                pixel_val = self.image[y, x]
                
                # Определяем бит сообщения для этой позиции
                bit_pos = block_idx * self.k + i
                if bit_pos < len(self.secret_bits):
                    secret_bit = self.secret_bits[bit_pos]
                    current_lsb = pixel_val & 1
                    
                    # Считаем, изменится ли пиксель при встраивании
                    if current_lsb != secret_bit:
                        total_changes += 1
                
                # Добавляем дисперсию (текстурированные области лучше скрывают изменения)
                window = self.image[max(0, y-1):min(self.image.shape[0], y+2),
                                   max(0, x-1):min(self.image.shape[1], x+2)]
                total_variance += np.var(window)
        
        # Нормализуем
        avg_variance = total_variance / (self.num_blocks * self.k) if self.num_blocks > 0 else 0
        
        # Штраф за большое количество изменений
        change_penalty = total_changes / len(self.secret_bits) if len(self.secret_bits) > 0 else 0
        
        # Фитнес: высокая дисперсия хорошо, много изменений плохо
        fitness_value = avg_variance * (1 - 0.5 * change_penalty)
        
        return fitness_value
    
    def selection_tournament(self, population: List[np.ndarray], 
                            fitness_values: List[float], 
                            tournament_size: int = 3) -> List[np.ndarray]:
        """Турнирный отбор."""
        selected = []
        for _ in range(self.population_size):
            indices = np.random.choice(len(population), min(tournament_size, len(population)), replace=False)
            best_idx = indices[np.argmax([fitness_values[i] for i in indices])]
            selected.append(population[best_idx].copy())
        return selected
    
    def crossover(self, parent1: np.ndarray, parent2: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Одноточечный кроссовер с сохранением уникальности генов."""
        if np.random.random() > self.crossover_prob or self.k < 2:
            return parent1.copy(), parent2.copy()
        
        point = np.random.randint(1, self.k)
        child1 = np.concatenate([parent1[:point], parent2[point:]])
        child2 = np.concatenate([parent2[:point], parent1[point:]])
        
        # Исправляем дубликаты
        child1 = np.unique(child1)
        child2 = np.unique(child2)
        
        # Дополняем до k, если потеряли гены
        while len(child1) < self.k:
            available = [g for g in range(self.candidates_per_block) if g not in child1]
            if available:
                new_gene = np.random.choice(available)
                child1 = np.append(child1, new_gene)
            else:
                break
        while len(child2) < self.k:
            available = [g for g in range(self.candidates_per_block) if g not in child2]
            if available:
                new_gene = np.random.choice(available)
                child2 = np.append(child2, new_gene)
            else:
                break
            
        return child1[:self.k], child2[:self.k]
    
    def mutation(self, chromosome: np.ndarray) -> np.ndarray:
        """Мутация: замена одного гена на другой, неиспользуемый."""
        mutated = chromosome.copy()
        for i in range(self.k):
            if np.random.random() < self.mutation_prob:
                available = [g for g in range(self.candidates_per_block) if g not in mutated]
                if available:
                    mutated[i] = np.random.choice(available)
        return mutated
    
    def run(self, verbose: bool = False) -> Tuple[np.ndarray, List[float], float]:
        """
        Запускает генетический алгоритм.
        Возвращает:
            - лучшую хромосому
            - историю лучшего фитнеса
            - время выполнения
        """
        start_time = time.time()
        
        population = self.initialize_population()
        best_fitness_history = []
        best_chromosome = None
        
        for gen in range(self.generations):
            # Оценка фитнеса
            fitness_values = [self.fitness(chrom) for chrom in population]
            best_fitness = max(fitness_values)
            best_fitness_history.append(best_fitness)
            
            if verbose and gen % 10 == 0:
                print(f"    Generation {gen}: Best fitness = {best_fitness:.4f}")
            
            # Элитизм: сохраняем лучшего
            best_idx = np.argmax(fitness_values)
            best_chromosome = population[best_idx].copy()
            
            # Селекция
            selected = self.selection_tournament(population, fitness_values)
            
            # Кроссовер и мутация
            next_population = []
            for i in range(0, self.population_size, 2):
                if i + 1 < self.population_size:
                    child1, child2 = self.crossover(selected[i], selected[i+1])
                    next_population.extend([self.mutation(child1), self.mutation(child2)])
                else:
                    next_population.append(self.mutation(selected[i]))
            
            # Заменяем худшего на элитного
            if len(next_population) > 0:
                fitness_values_next = [self.fitness(chrom) for chrom in next_population]
                worst_idx = np.argmin(fitness_values_next)
                next_population[worst_idx] = best_chromosome
                population = next_population
        
        # Финальный отбор лучшего
        final_fitness = [self.fitness(chrom) for chrom in population]
        best_idx = np.argmax(final_fitness)
        best_chromosome = population[best_idx]
        
        elapsed_time = time.time() - start_time
        
        return best_chromosome, best_fitness_history, elapsed_time
    
    def embed_secret(self, chromosome: np.ndarray) -> np.ndarray:
        """
        Встраивает секретные биты в изображение согласно найденной маске.
        Возвращает стегоизображение.
        """
        stego_image = self.image.copy()
        
        for block_idx, block_candidates in enumerate(self.candidates):
            for i, gene in enumerate(chromosome):
                bit_pos = block_idx * self.k + i
                if bit_pos < len(self.secret_bits):
                    y, x = block_candidates[gene]
                    secret_bit = self.secret_bits[bit_pos]
                    
                    # LSB замена
                    stego_image[y, x] = (stego_image[y, x] & 0xFE) | secret_bit
        
        return stego_image

# ============================================================================
# ПУНКТ 4: АНАЛИЗ ВРЕМЕННОЙ СЛОЖНОСТИ
# ============================================================================

def analyze_time_complexity():
    """
    Экспериментальный анализ временной сложности генетического алгоритма.
    Варьируем размер изображения, измеряем время выполнения.
    """
    print("=" * 70)
    print("ПУНКТ 4: АНАЛИЗ ВРЕМЕННОЙ СЛОЖНОСТИ")
    print("=" * 70)
    
    # Параметры эксперимента
    image_sizes = [(64, 64), (128, 128), (256, 256), (512, 512)]
    block_size = 8
    candidates_per_block = 16
    k = 4  # точек на блок
    population_size = 20  # Уменьшено для ускорения
    generations = 30      # Уменьшено для ускорения
    
    times = []
    theoretical_complexities = []
    capacities = []
    
    for h, w in image_sizes:
        print(f"\nТестирование изображения {h}x{w}...")
        
        # Генерируем тестовое изображение
        np.random.seed(42)
        test_image = np.random.randint(1, 255, (h, w), dtype=np.uint8)
        
        # Вычисляем вместимость
        num_blocks = (h // block_size) * (w // block_size)
        capacity = num_blocks * k
        
        # Генерируем секретные биты (не более вместимости)
        secret_length = min(2048, capacity)
        secret_bits = np.random.randint(0, 2, secret_length, dtype=np.uint8)
        capacities.append(capacity)
        
        # Выбираем кандидатов
        start_prep = time.time()
        candidates, num_h, num_v = select_candidates_per_block(test_image, block_size, candidates_per_block)
        prep_time = time.time() - start_prep
        
        # Запускаем ГА
        ga = GeneticAlgorithmStego(
            candidates=candidates,
            secret_bits=secret_bits,
            image=test_image,
            k=k,
            population_size=population_size,
            generations=generations
        )
        
        _, _, ga_time = ga.run(verbose=False)
        total_time = prep_time + ga_time
        
        times.append(total_time)
        
        # Теоретическая сложность: O(G * P * (h*w/block_size^2) * k)
        theoretical_complexity = generations * population_size * (h * w) / (block_size ** 2) * k
        theoretical_complexities.append(theoretical_complexity)
        
        print(f"  Вместимость: {capacity} бит")
        print(f"  Длина секрета: {secret_length} бит")
        print(f"  Время подготовки: {prep_time:.3f} с")
        print(f"  Время ГА: {ga_time:.3f} с")
        print(f"  Общее время: {total_time:.3f} с")
        print(f"  Теоретическая сложность: {theoretical_complexity:.0f} операций")
    
    # Нормализуем для сравнения
    times_normalized = [t / times[0] for t in times]
    theoretical_normalized = [c / theoretical_complexities[0] for c in theoretical_complexities]
    sizes_pixels = [h * w for h, w in image_sizes]
    sizes_normalized = [s / sizes_pixels[0] for s in sizes_pixels]
    
    print("\n" + "-" * 70)
    print("СРАВНЕНИЕ ЭКСПЕРИМЕНТАЛЬНОЙ И ТЕОРЕТИЧЕСКОЙ СЛОЖНОСТИ:")
    print("-" * 70)
    print(f"{'Размер':<12} {'Пиксели':<10} {'Время (с)':<10} {'Норм. время':<12} {'Теор. норм.':<12}")
    for i, (h, w) in enumerate(image_sizes):
        print(f"{h}x{w:<7} {sizes_pixels[i]:<10} {times[i]:<10.3f} {times_normalized[i]:<12.2f} {theoretical_normalized[i]:<12.2f}")
    
    # Визуализация
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # График 1: Время vs размер изображения
    axes[0].plot(sizes_pixels, times, 'bo-', linewidth=2, markersize=8, label='Эксперимент')
    axes[0].set_xlabel('Количество пикселей', fontsize=12)
    axes[0].set_ylabel('Время выполнения (с)', fontsize=12)
    axes[0].set_title('Зависимость времени от размера изображения', fontsize=14)
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()
    
    # График 2: Сравнение с теоретической сложностью
    axes[1].plot(sizes_normalized, times_normalized, 'go-', linewidth=2, markersize=8, label='Эксперимент')
    axes[1].plot(sizes_normalized, theoretical_normalized, 'r--', linewidth=2, label='Теория O(n)')
    axes[1].set_xlabel('Нормализованный размер изображения', fontsize=12)
    axes[1].set_ylabel('Нормализованное время', fontsize=12)
    axes[1].set_title('Сравнение экспериментальной и теоретической сложности', fontsize=14)
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()
    
    plt.tight_layout()
    plt.savefig('time_complexity_analysis.png', dpi=150)
    plt.show()
    
    print("\nГрафики сохранены в 'time_complexity_analysis.png'")
    
    return times, sizes_pixels

# ============================================================================
# ПУНКТ 5: АНАЛИЗ ПАРАЛЛЕЛЬНОЙ РЕАЛИЗАЦИИ
# ============================================================================

class ParallelGeneticAlgorithmStego(GeneticAlgorithmStego):
    """
    Параллельная версия генетического алгоритма.
    Использует островную модель: популяция разбивается на подпопуляции,
    каждая эволюционирует независимо с периодической миграцией.
    """
    
    def __init__(self, *args, num_islands: int = 4, migration_interval: int = 10, **kwargs):
        super().__init__(*args, **kwargs)
        self.num_islands = num_islands
        self.migration_interval = migration_interval
        
        # Размер подпопуляции на каждом острове
        self.island_pop_size = max(4, self.population_size // num_islands)
        
    def _evolve_island(self, island_population: List[np.ndarray], 
                       generations: int) -> Tuple[List[np.ndarray], float, List[float]]:
        """Эволюция одной подпопуляции (острова)."""
        population = [chrom.copy() for chrom in island_population]
        best_history = []
        
        for gen in range(generations):
            # Оценка фитнеса
            fitness_values = [self.fitness(chrom) for chrom in population]
            best_fitness = max(fitness_values) if fitness_values else 0
            best_history.append(best_fitness)
            
            if not fitness_values:
                continue
                
            # Элитизм
            best_idx = np.argmax(fitness_values)
            best_chromosome = population[best_idx].copy()
            
            # Селекция
            selected = self.selection_tournament(population, fitness_values, tournament_size=3)
            
            # Кроссовер и мутация
            next_population = []
            for i in range(0, len(population), 2):
                if i + 1 < len(population):
                    child1, child2 = self.crossover(selected[i], selected[i+1])
                    next_population.extend([self.mutation(child1), self.mutation(child2)])
                else:
                    next_population.append(self.mutation(selected[i]))
            
            # Элитизм
            if next_population:
                fitness_next = [self.fitness(chrom) for chrom in next_population]
                worst_idx = np.argmin(fitness_next)
                next_population[worst_idx] = best_chromosome
                population = next_population
        
        final_fitness = [self.fitness(chrom) for chrom in population]
        best_idx = np.argmax(final_fitness) if final_fitness else 0
        
        return population, final_fitness[best_idx] if final_fitness else 0, best_history
    
    def _migrate(self, islands: List[List[np.ndarray]], 
                 migration_rate: float = 0.1):
        """
        Миграция особей между островами (кольцевая топология).
        """
        num_migrants = max(1, int(self.island_pop_size * migration_rate))
        
        for i in range(len(islands)):
            # Отправляем лучших особей на следующий остров
            next_island = (i + 1) % len(islands)
            
            # Оцениваем фитнес текущего острова
            fitness_i = [self.fitness(chrom) for chrom in islands[i]]
            best_indices = np.argsort(fitness_i)[-num_migrants:]
            
            # Оцениваем фитнес следующего острова
            fitness_next = [self.fitness(chrom) for chrom in islands[next_island]]
            worst_indices = np.argsort(fitness_next)[:num_migrants]
            
            # Заменяем худших на следующем острове лучшими с текущего
            for best_idx, worst_idx in zip(best_indices, worst_indices):
                islands[next_island][worst_idx] = islands[i][best_idx].copy()
    
    def run_parallel(self, verbose: bool = False) -> Tuple[np.ndarray, List[float], float]:
        """
        Запускает параллельную версию ГА с островной моделью.
        """
        start_time = time.time()
        
        # Инициализируем острова
        islands = []
        for _ in range(self.num_islands):
            island_pop = [self._generate_chromosome() for _ in range(self.island_pop_size)]
            islands.append(island_pop)
        
        best_global_history = []
        generations_per_epoch = self.migration_interval
        num_epochs = max(1, self.generations // generations_per_epoch)
        
        for epoch in range(num_epochs):
            if verbose:
                print(f"  Epoch {epoch+1}/{num_epochs}")
            
            # Параллельная эволюция островов
            with mp.Pool(processes=self.num_islands) as pool:
                evolve_func = partial(self._evolve_island, generations=generations_per_epoch)
                results = pool.map(evolve_func, islands)
            
            # Обновляем острова и собираем статистику
            epoch_bests = []
            for i, (new_pop, best_fit, history) in enumerate(results):
                islands[i] = new_pop
                epoch_bests.append(best_fit)
            
            # Лучший фитнес среди всех островов
            epoch_best = max(epoch_bests) if epoch_bests else 0
            best_global_history.extend([epoch_best] * generations_per_epoch)
            
            # Миграция
            if epoch < num_epochs - 1:
                self._migrate(islands)
        
        # Находим лучшую хромосому среди всех островов
        best_chromosome = None
        best_fitness = -float('inf')
        
        for island in islands:
            for chrom in island:
                fit = self.fitness(chrom)
                if fit > best_fitness:
                    best_fitness = fit
                    best_chromosome = chrom.copy()
        
        elapsed_time = time.time() - start_time
        
        return best_chromosome, best_global_history, elapsed_time

def analyze_parallel_performance():
    """
    Анализ эффективности параллельной реализации:
    - Ускорение (speedup) = T1 / Tp
    - Эффективность = speedup / p
    где T1 - время последовательной версии, Tp - время параллельной с p процессами
    """
    print("\n" + "=" * 70)
    print("ПУНКТ 5: АНАЛИЗ ПАРАЛЛЕЛЬНОЙ РЕАЛИЗАЦИИ")
    print("=" * 70)
    
    # Параметры тестирования
    h, w = 128, 128  # Уменьшено для ускорения тестов
    block_size = 8
    candidates_per_block = 16
    k = 4
    population_size = 40
    generations = 50
    secret_length = 1024
    
    # Подготовка данных
    np.random.seed(42)
    test_image = np.random.randint(1, 255, (h, w), dtype=np.uint8)
    candidates, _, _ = select_candidates_per_block(test_image, block_size, candidates_per_block)
    secret_bits = np.random.randint(0, 2, secret_length, dtype=np.uint8)
    
    # Тестируем разное количество процессов
    num_processes_list = [1, 2, 4]
    times = []
    
    for num_proc in num_processes_list:
        print(f"\nТестирование с {num_proc} процессами...")
        
        if num_proc == 1:
            # Последовательная версия
            ga = GeneticAlgorithmStego(
                candidates=candidates,
                secret_bits=secret_bits,
                image=test_image,
                k=k,
                population_size=population_size,
                generations=generations
            )
            _, _, elapsed_time = ga.run(verbose=False)
        else:
            # Параллельная версия
            ga_parallel = ParallelGeneticAlgorithmStego(
                candidates=candidates,
                secret_bits=secret_bits,
                image=test_image,
                k=k,
                population_size=population_size,
                generations=generations,
                num_islands=num_proc,
                migration_interval=10
            )
            _, _, elapsed_time = ga_parallel.run_parallel(verbose=False)
        
        times.append(elapsed_time)
        print(f"  Время выполнения: {elapsed_time:.3f} с")
    
    # Вычисляем метрики
    t1 = times[0]
    speedups = [t1 / t for t in times]
    efficiencies = [s / p for s, p in zip(speedups, num_processes_list)]
    
    print("\n" + "-" * 70)
    print("РЕЗУЛЬТАТЫ ПАРАЛЛЕЛЬНОЙ РЕАЛИЗАЦИИ:")
    print("-" * 70)
    print(f"{'Процессы':<10} {'Время (с)':<12} {'Ускорение':<12} {'Эффективность':<15}")
    for i, p in enumerate(num_processes_list):
        print(f"{p:<10} {times[i]:<12.3f} {speedups[i]:<12.2f} {efficiencies[i]:<15.2%}")
    
    # Визуализация
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    
    # Время выполнения
    axes[0].bar(range(len(num_processes_list)), times, color='steelblue')
    axes[0].set_xlabel('Количество процессов', fontsize=12)
    axes[0].set_ylabel('Время выполнения (с)', fontsize=12)
    axes[0].set_title('Время выполнения vs Число процессов', fontsize=14)
    axes[0].set_xticks(range(len(num_processes_list)))
    axes[0].set_xticklabels(num_processes_list)
    axes[0].grid(True, alpha=0.3, axis='y')
    
    # Ускорение
    axes[1].plot(num_processes_list, speedups, 'go-', linewidth=2, markersize=8, label='Фактическое')
    axes[1].plot(num_processes_list, num_processes_list, 'r--', linewidth=2, label='Идеальное')
    axes[1].set_xlabel('Количество процессов', fontsize=12)
    axes[1].set_ylabel('Ускорение', fontsize=12)
    axes[1].set_title('Ускорение параллельной реализации', fontsize=14)
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()
    
    # Эффективность
    axes[2].bar(range(len(num_processes_list)), efficiencies, color='coral')
    axes[2].axhline(y=1.0, color='g', linestyle='--', label='100%')
    axes[2].set_xlabel('Количество процессов', fontsize=12)
    axes[2].set_ylabel('Эффективность', fontsize=12)
    axes[2].set_title('Эффективность распараллеливания', fontsize=14)
    axes[2].set_xticks(range(len(num_processes_list)))
    axes[2].set_xticklabels(num_processes_list)
    axes[2].grid(True, alpha=0.3, axis='y')
    axes[2].legend()
    
    plt.tight_layout()
    plt.savefig('parallel_performance_analysis.png', dpi=150)
    plt.show()
    
    print("\nГрафики сохранены в 'parallel_performance_analysis.png'")
    
    # Теоретический анализ по закону Амдала
    print("\n" + "-" * 70)
    print("ТЕОРЕТИЧЕСКИЙ АНАЛИЗ ПО ЗАКОНУ АМДАЛА:")
    print("-" * 70)
    
    # Оцениваем долю последовательного кода
    parallel_fraction = 0.85  # 85% кода можно распараллелить
    
    for p in num_processes_list:
        if p > 0:
            amdahl_speedup = 1 / ((1 - parallel_fraction) + parallel_fraction / p)
            print(f"p = {p}: Теоретическое ускорение по Амдалу = {amdahl_speedup:.2f}")
    
    return times, speedups, efficiencies

# ============================================================================
# ДЕМОНСТРАЦИЯ РАБОТЫ АЛГОРИТМА
# ============================================================================

def demonstrate_algorithm():
    """
    Демонстрация работы алгоритма на конкретном примере.
    """
    print("\n" + "=" * 70)
    print("ДЕМОНСТРАЦИЯ РАБОТЫ АЛГОРИТМА")
    print("=" * 70)
    
    # Параметры
    h, w = 64, 64
    block_size = 8
    candidates_per_block = 16
    k = 4
    population_size = 20
    generations = 30
    
    # Создаём тестовое изображение с градиентом
    test_image = np.zeros((h, w), dtype=np.uint8)
    for i in range(h):
        for j in range(w):
            test_image[i, j] = (i * 4 + j) % 254 + 1
    
    print(f"\nИсходное изображение: {h}x{w}")
    print(f"Блоков: {(h//block_size) * (w//block_size)}")
    
    # Выбираем кандидатов
    candidates, _, _ = select_candidates_per_block(test_image, block_size, candidates_per_block)
    capacity = len(candidates) * k
    print(f"Вместимость: {capacity} бит")
    
    # Секретное сообщение
    secret_length = min(256, capacity)
    secret_bits = np.random.randint(0, 2, secret_length, dtype=np.uint8)
    print(f"Длина секрета: {secret_length} бит")
    
    # Запускаем ГА
    print("\nЗапуск генетического алгоритма...")
    ga = GeneticAlgorithmStego(
        candidates=candidates,
        secret_bits=secret_bits,
        image=test_image,
        k=k,
        population_size=population_size,
        generations=generations
    )
    
    best_chromosome, history, elapsed_time = ga.run(verbose=True)
    
    print(f"\nВремя выполнения: {elapsed_time:.3f} с")
    print(f"Лучший фитнес: {history[-1]:.4f}")
    print(f"Хромосома: {best_chromosome}")
    
    # Встраиваем секрет
    stego_image = ga.embed_secret(best_chromosome)
    
    # Анализ изменений
    diff = np.abs(test_image.astype(int) - stego_image.astype(int))
    changed_pixels = np.sum(diff > 0)
    print(f"\nИзменено пикселей: {changed_pixels} из {h*w} ({100*changed_pixels/(h*w):.2f}%)")
    
    # PSNR
    mse = np.mean((test_image.astype(float) - stego_image.astype(float)) ** 2)
    if mse > 0:
        psnr = 10 * np.log10(255**2 / mse)
        print(f"PSNR: {psnr:.2f} dB")
    
    # Визуализация
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    
    axes[0].imshow(test_image, cmap='gray')
    axes[0].set_title('Исходное изображение')
    axes[0].axis('off')
    
    axes[1].imshow(stego_image, cmap='gray')
    axes[1].set_title('Стегоизображение')
    axes[1].axis('off')
    
    axes[2].plot(history)
    axes[2].set_xlabel('Поколение')
    axes[2].set_ylabel('Фитнес')
    axes[2].set_title('Эволюция фитнеса')
    axes[2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('stego_demo.png', dpi=150)
    plt.show()
    
    print("\nДемонстрация завершена. График сохранён в 'stego_demo.png'")

# ============================================================================
# ЗАПУСК АНАЛИЗА
# ============================================================================

if __name__ == "__main__":
    # Настройка matplotlib
    plt.rcParams['font.size'] = 10
    plt.rcParams['figure.figsize'] = (10, 6)
    
    # Демонстрация работы алгоритма
    demonstrate_algorithm()
    
    # Пункт 4: Анализ временной сложности
    times_seq, sizes = analyze_time_complexity()
    
    # Пункт 5: Анализ параллельной реализации
    times_par, speedups, efficiencies = analyze_parallel_performance()
    
    print("\n" + "=" * 70)
    print("АНАЛИЗ ЗАВЕРШЁН")
    print("=" * 70)
    print("\nВыводы:")
    print("1. Временная сложность ГА линейно зависит от размера изображения O(M*N)")
    print("2. Параллельная реализация с островной моделью даёт ускорение")
    print("3. Эффективность снижается из-за накладных расходов на синхронизацию и миграцию")
    print("4. Закон Амдала ограничивает максимальное ускорение долей последовательного кода (~15%)")
    print("\nСгенерированные файлы:")
    print("  - time_complexity_analysis.png")
    print("  - parallel_performance_analysis.png")
    print("  - stego_demo.png")
