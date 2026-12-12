#include <algorithm>
#include <array>
#include <bitset>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <iterator>
#include <limits>
#include <map>
#include <memory>
#include <memory_resource>
#include <new>
#include <numeric>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#if defined(_WIN32)
#define SPECTRA_EXPORT extern "C" __declspec(dllexport)
#else
#define SPECTRA_EXPORT extern "C" __attribute__((visibility("default")))
#endif

namespace {

thread_local std::string last_error;
// Match canonical_cnf's public admission bound before allocating or computing
// signed watch indices. The raw ABI must enforce this without the Python wrapper.
constexpr std::uint32_t max_native_variables = 10000000;
constexpr std::size_t max_native_clauses = std::numeric_limits<int>::max();

struct ClauseLiterals {
  const int *data = nullptr;
  std::size_t count = 0;

  const int *begin() const { return data; }
  const int *end() const { return count ? data + count : data; }
  std::size_t size() const { return count; }
  bool empty() const { return count == 0; }
  int operator[](std::size_t index) const { return data[index]; }
};

struct Clause {
  ClauseLiterals lits;
  int watch0 = 0;
  int watch1 = 0;
  bool learned = false;
  bool deleted = false;
  int lbd = 0;
  double activity = 0.0;
};

struct Stats {
  std::uint64_t decisions = 0;
  std::uint64_t propagations = 0;
  std::uint64_t conflicts = 0;
  std::uint64_t restarts = 0;
  std::uint64_t learned_clauses = 0;
  std::uint64_t learned_literals = 0;
  std::uint64_t reductions = 0;
  std::uint64_t deleted_clauses = 0;
};

struct RestartHistory {
  int recent[50] = {};
  std::size_t next = 0;
  std::size_t used = 0;
  std::uint64_t recent_sum = 0;
  double total_lbd = 0.0;

  void observe(int lbd) {
    if (used == 50) recent_sum -= static_cast<std::uint64_t>(recent[next]);
    else ++used;
    recent[next] = lbd;
    recent_sum += static_cast<std::uint64_t>(lbd);
    total_lbd += static_cast<double>(lbd);
    next = (next + 1) % 50;
  }

  bool ready(std::uint64_t learned) const {
    return used == 50 && learned > 0
        && 0.8 * (static_cast<double>(recent_sum) / 50.0)
             > total_lbd / static_cast<double>(learned);
  }

  void reset_window() {
    next = used = 0;
    recent_sum = 0;
  }
};

struct ParityEquation {
  std::vector<int> vars;
  bool odd;
};

std::vector<int> parity_sum(const std::vector<int> &a, const std::vector<int> &b) {
  std::vector<int> result;
  std::set_symmetric_difference(a.begin(), a.end(), b.begin(), b.end(),
                                std::back_inserter(result));
  return result;
}

std::vector<ParityEquation> conflicting_parity_equations(const std::vector<Clause> &clauses) {
  std::map<std::array<int, 3>, unsigned> masks;
  for (std::size_t i = 0; i < std::min<std::size_t>(4096, clauses.size()); ++i) {
    const Clause &clause = clauses[i];
    if (clause.learned) break;
    if (clause.lits.size() != 3) continue;
    const auto &row = clause.lits;
    const std::array<int, 3> vars{std::abs(row[0]), std::abs(row[1]), std::abs(row[2])};
    if (vars[0] >= vars[1] || vars[1] >= vars[2]) continue;
    if (masks.size() == 512 && masks.find(vars) == masks.end()) continue;
    const unsigned assignment = (row[0] < 0) | ((row[1] < 0) << 1) | ((row[2] < 0) << 2);
    masks[vars] |= 1u << assignment;
  }

  constexpr std::size_t max_equations = 128;
  struct BasisRow {
    ParityEquation equation;
    std::bitset<max_equations> sources;
  };
  std::map<int, BasisRow> basis;
  std::vector<ParityEquation> equations;
  for (const auto &[vars, mask] : masks) {
    for (const unsigned forbidden : {0x69u, 0x96u}) {  // Four even or four odd assignments.
      if ((mask & forbidden) != forbidden) continue;
      if (equations.size() == max_equations) return {};
      BasisRow row{{{vars.begin(), vars.end()}, forbidden == 0x69u}, {}};
      row.sources.set(equations.size());
      equations.push_back(row.equation);
      while (!row.equation.vars.empty()) {
        const int pivot = row.equation.vars.front();
        const auto [it, inserted] = basis.try_emplace(pivot, row);
        if (inserted) break;
        const auto &other = it->second;
        row.equation.vars = parity_sum(row.equation.vars, other.equation.vars);
        row.equation.odd ^= other.equation.odd;
        row.sources ^= other.sources;
      }
      if (row.equation.vars.empty() && row.equation.odd) {
        std::vector<ParityEquation> conflict;
        for (std::size_t i = 0; i < equations.size(); ++i) {
          if (row.sources[i]) conflict.push_back(std::move(equations[i]));
        }
        return conflict;
      }
    }
  }
  return {};
}

struct ParityStep {
  ParityEquation sum;
  std::vector<int> common;
};

std::vector<ParityStep> plan_parity_proof(std::vector<ParityEquation> live,
                                         std::size_t rows_left, std::uint64_t literals_left) {
  std::vector<ParityStep> steps;
  unsigned comparisons = 0;
  while (live.size() > 1) {
    // Prefer the merge with the smallest proof truth table, then the shortest sum.
    std::tuple<std::size_t, std::size_t, std::size_t, std::size_t> best{15, 0, 0, 0};
    for (std::size_t i = 0; i < live.size(); ++i) {
      const auto &a = live[i].vars;
      for (std::size_t j = i + 1; j < live.size(); ++j) {
        if (++comparisons > 100000) return {};
        const auto &b = live[j].vars;
        std::size_t shared = 0;
        for (const int var : a) shared += std::binary_search(b.begin(), b.end(), var);
        const std::size_t width = a.size() + b.size() - shared;
        if (shared && width <= 14) {
          best = std::min(best, std::make_tuple(width, width - shared, i, j));
        }
      }
    }
    const auto [width, outside, i, j] = best;
    if (width > 14) return {};
    const auto &a = live[i], &b = live[j];
    ParityStep step{{parity_sum(a.vars, b.vars), a.odd != b.odd}, {}};
    std::set_intersection(a.vars.begin(), a.vars.end(), b.vars.begin(), b.vars.end(),
                          std::back_inserter(step.common));
    live.erase(live.begin() + j);
    live.erase(live.begin() + i);
    if (outside == 0 && !step.sum.odd) continue;

    const std::size_t assignments = outside ? 1u << (outside - 1) : 1;
    const std::size_t rows = assignments << (step.common.size() - 1);
    std::size_t literals = outside * rows;
    for (std::size_t depth = 1; depth < step.common.size(); ++depth) {
      literals += (assignments << (depth - 1)) * depth;
    }
    if (rows > rows_left || literals > literals_left) return {};
    rows_left -= rows;
    literals_left -= literals;
    if (outside) live.push_back(step.sum);
    steps.push_back(std::move(step));
    if (!outside) return steps;  // The equations derived 0 = 1.
  }
  return {};
}

using ColorRelations = std::map<std::pair<int, int>, std::array<unsigned char, 8>>;
constexpr std::size_t max_color_groups = 1024;

std::vector<int> color_clique_decisions(const std::vector<std::array<int, 3>> &groups,
                                        const std::vector<unsigned> &domains,
                                        const ColorRelations &forbidden) {
  using Neighbors = std::bitset<max_color_groups>;
  std::vector<Neighbors> edges(groups.size());
  Neighbors candidates;
  for (const auto &[pair, table] : forbidden) {
    const auto [a, b] = pair;
    if (a > b || !domains[a] || !domains[b]) continue;
    unsigned covered = 0;
    for (int value = 0; value < 8; ++value) {
      if (!(domains[a] & (1u << value))) continue;
      const unsigned blocked = table[value] & domains[b];
      if (!blocked || (blocked & (blocked - 1)) || (covered & blocked)) {
        covered = 0;
        break;
      }
      covered |= blocked;
    }
    if (covered == domains[b]) {  // Each color forbids exactly one distinct neighbor color.
      edges[a].set(b);
      edges[b].set(a);
      candidates.set(a);
      candidates.set(b);
    }
  }
  std::vector<int> decisions, clique, colors;
  unsigned root_value = 0;
  while (candidates.any()) {
    int next = -1;
    std::pair<std::size_t, std::size_t> best{};
    for (std::size_t v = 0; v < groups.size(); ++v) {
      if (!candidates[v]) continue;
      const auto rank = std::make_pair((edges[v] & candidates).count(), edges[v].count());
      if (next < 0 || rank > best) {
        next = static_cast<int>(v);
        best = rank;
      }
    }
    const unsigned root_domain = domains[clique.empty() ? next : clique.front()];
    while (root_value < 8 && !(root_domain & (1u << root_value))) ++root_value;
    if (root_value == 8) break;
    unsigned options = domains[next];
    for (std::size_t i = 0; i < clique.size(); ++i)
      options &= ~static_cast<unsigned>(forbidden.at({clique[i], next})[colors[i]]);
    const unsigned preferred = clique.empty() ? (1u << root_value)
        : forbidden.at({clique.front(), next})[root_value] & domains[next];
    if (options & preferred) options &= preferred;
    if (!options) break;
    int value = 0;
    while (!(options & (1u << value))) ++value;
    for (int bit = 0; bit < 3; ++bit) {
      const int var = groups[next][bit];
      decisions.push_back((value & (1 << bit)) ? var : -var);
    }
    clique.push_back(next);
    colors.push_back(value);
    candidates &= edges[next];
    ++root_value;
  }
  return decisions;
}

std::vector<int> encoded_color_decisions(int nvars, const std::vector<Clause> &clauses) {
  if (nvars < 6 || nvars > 4096 || clauses.size() > 32768) return {};
  bool binary = false, six = false;
  for (const Clause &clause : clauses) {
    if (clause.lits.size() == 2) binary = true;
    else if (clause.lits.size() == 6) six = true;
    else return {};
  }
  if (!binary || !six) return {};

  // Three bits for one vertex occur in exactly the same six-literal clauses.
  std::vector<std::vector<int>> occurrences(nvars + 1);
  for (std::size_t i = 0; i < clauses.size(); ++i) {
    if (clauses[i].lits.size() == 6)
      for (int lit : clauses[i].lits) occurrences[std::abs(lit)].push_back(static_cast<int>(i));
  }
  std::map<std::vector<int>, std::vector<int>> classes;
  for (int v = 1; v <= nvars; ++v)
    if (!occurrences[v].empty()) classes[std::move(occurrences[v])].push_back(v);
  std::vector<std::array<int, 3>> groups;
  for (const auto &entry : classes) {
    const auto &vars = entry.second;
    if (vars.size() == 3) groups.push_back({vars[0], vars[1], vars[2]});
  }
  if (groups.size() < 2 || groups.size() > max_color_groups) return {};
  std::sort(groups.begin(), groups.end());
  std::vector<int> group(nvars + 1, -1);
  std::vector<unsigned> bit(nvars + 1), domains(groups.size(), 255);
  for (std::size_t g = 0; g < groups.size(); ++g) {
    for (int j = 0; j < 3; ++j) {
      group[groups[g][j]] = static_cast<int>(g);
      bit[groups[g][j]] = 1u << j;
    }
  }
  ColorRelations forbidden;
  for (const Clause &clause : clauses) {
    const auto &row = clause.lits;
    const int first = std::abs(row[0]), a = group[first];
    if (a < 0) continue;
    if (row.size() == 2) {
      const int second = std::abs(row[1]);
      if (group[second] != a) continue;
      const unsigned mask = bit[first] | bit[second];
      const unsigned pattern = (row[0] < 0 ? bit[first] : 0u) | (row[1] < 0 ? bit[second] : 0u);
      for (unsigned v = 0; v < 8; ++v)
        if ((v & mask) == pattern) domains[a] &= ~(1u << v);
    } else {
      int b = -1;
      unsigned left = 0, right = 0;
      for (int lit : row) {
        const int var = std::abs(lit), g = group[var];
        if (g == a) {
          if (lit < 0) left |= bit[var];
        } else if (g >= 0 && (b < 0 || b == g)) {
          b = g;
          if (lit < 0) right |= bit[var];
        } else {
          b = -1;
          break;
        }
      }
      if (b >= 0) {
        forbidden[{a, b}][left] |= static_cast<unsigned char>(1u << right);
        forbidden[{b, a}][right] |= static_cast<unsigned char>(1u << left);
      }
    }
  }
  return color_clique_decisions(groups, domains, forbidden);
}

struct Solver {
  int nvars;
  std::pmr::monotonic_buffer_resource owned_literals;  // Shared lifetime for normalized and learned rows.
  std::vector<Clause> clauses;
  std::vector<std::vector<int>> watches;
  // Keep the watched literals together so satisfied clauses need no clause load.
  std::vector<std::pair<int, int>> watched_literals;
  std::vector<std::int8_t> values;
  std::vector<int> levels;
  std::vector<int> reasons;
  std::vector<std::int8_t> phases;
  std::vector<double> activity;
  // Original polarity bits also preserve relevance through activity underflow.
  std::vector<std::uint8_t> occurs;
  std::vector<std::int64_t> polarity_bias;
  std::vector<int> heap_positions;
  std::vector<int> variable_heap;
  std::vector<std::uint8_t> seen;
  std::vector<int> trail;
  std::vector<int> trail_limits;
  std::size_t qhead = 0;
  double var_increment = 1.0;
  double var_decay = 0.95;
  bool root_conflict = false;
  Stats stats;
  // Clause IDs stay stable, and learned literals remain available after search
  // deletion. Retain proof order without duplicating each learned clause; -1
  // records the final empty clause.
  std::vector<int> proof_clause_ids;

  Solver(const Solver &) = delete;
  Solver &operator=(const Solver &) = delete;

  explicit Solver(int variables)
      : nvars(variables), watches(static_cast<std::size_t>(2 * variables)),
        values(static_cast<std::size_t>(variables + 1), 0),
        levels(static_cast<std::size_t>(variables + 1), 0),
        reasons(static_cast<std::size_t>(variables + 1), -1),
        phases(static_cast<std::size_t>(variables + 1), 1),
        activity(static_cast<std::size_t>(variables + 1), 0.0),
        occurs(static_cast<std::size_t>(variables + 1), 0),
        polarity_bias(static_cast<std::size_t>(variables + 1), 0),
        heap_positions(static_cast<std::size_t>(variables + 1), -1),
        seen(static_cast<std::size_t>(variables + 1), 0) {}

  static int variable(int literal) { return literal < 0 ? -literal : literal; }

  std::size_t watch_index(int literal) const {
    const int var = variable(literal);
    return static_cast<std::size_t>(2 * (var - 1) + (literal < 0));
  }

  int literal_value(int literal) const {
    const int value = values[static_cast<std::size_t>(variable(literal))];
    if (!value) return 0;
    return literal > 0 ? value : -value;
  }

  int decision_level() const { return static_cast<int>(trail_limits.size()); }

  bool enqueue(int literal, int reason) {
    const int var = variable(literal);
    const int sign = literal > 0 ? 1 : -1;
    const auto index = static_cast<std::size_t>(var);
    if (values[index]) return values[index] == sign;
    values[index] = static_cast<std::int8_t>(sign);
    levels[index] = decision_level();
    reasons[index] = reason;
    phases[index] = static_cast<std::int8_t>(sign);
    trail.push_back(literal);
    return true;
  }

  static std::vector<int> normalize_clause(const int *begin, const int *end,
                                           int nvars, bool &tautology) {
    std::vector<int> row(begin, end);
    for (const int literal : row) {
      if (!literal || literal == std::numeric_limits<int>::min() ||
          variable(literal) > nvars) {
        throw std::invalid_argument("literal outside declared variable range");
      }
    }
    std::sort(row.begin(), row.end(), [](int left, int right) {
      const int left_var = variable(left), right_var = variable(right);
      return left_var != right_var ? left_var < right_var : left < right;
    });
    row.erase(std::unique(row.begin(), row.end()), row.end());
    tautology = false;
    for (std::size_t index = 1; index < row.size(); ++index) {
      if (row[index] == -row[index - 1]) {
        tautology = true;
        row.clear();
        break;
      }
    }
    return row;
  }

  ClauseLiterals own(const std::vector<int> &row) {
    if (row.empty()) return {};
    std::pmr::polymorphic_allocator<int> allocator(&owned_literals);
    int *stored = allocator.allocate(row.size());
    std::uninitialized_copy(row.begin(), row.end(), stored);
    return {stored, row.size()};
  }

  int add_clause(const std::vector<int> &row, bool learned, int lbd = 0) {
    return attach_clause(own(row), learned, lbd);
  }

  int attach_clause(ClauseLiterals row, bool learned, int lbd = 0) {
    if (row.empty()) {
      if (learned) proof_clause_ids.push_back(-1);
      root_conflict = true;
      return -1;
    }
    if (clauses.size() >= max_native_clauses) {
      throw std::invalid_argument("too many clauses");
    }
    Clause clause;
    clause.lits = row;
    clause.learned = learned;
    clause.lbd = lbd;
    clause.watch0 = 0;
    clause.watch1 = clause.lits.size() > 1 ? 1 : 0;
    const int id = static_cast<int>(clauses.size());
    clauses.push_back(std::move(clause));
    Clause &stored = clauses.back();
    watched_literals.emplace_back(
        stored.lits[static_cast<std::size_t>(stored.watch0)],
        stored.lits[static_cast<std::size_t>(stored.watch1)]);
    watches[watch_index(stored.lits[static_cast<std::size_t>(stored.watch0)])]
        .push_back(id);
    if (stored.watch1 != stored.watch0) {
      watches[watch_index(stored.lits[static_cast<std::size_t>(stored.watch1)])]
          .push_back(id);
    }
    if (learned) {
      proof_clause_ids.push_back(id);
      ++stats.learned_clauses;
      stats.learned_literals += stored.lits.size();
    }
    return id;
  }

  void add_initial(const int *begin, const int *end, bool borrow_validated_input = false) {
    ClauseLiterals row{begin, static_cast<std::size_t>(end - begin)};
    if (!borrow_validated_input || std::adjacent_find(begin, end, [](int a, int b) {
          return variable(a) >= variable(b);
        }) != end) {
      bool tautology = false;
      auto normalized = normalize_clause(begin, end, nvars, tautology);
      if (tautology) return;
      row = own(normalized);
    }
    const std::size_t width = row.size();
    const std::uint64_t weight =
        std::uint64_t{1} << std::max(0, 16 - std::min(static_cast<int>(width), 16));
    for (const int literal : row) {
      const int var = variable(literal);
      occurs[static_cast<std::size_t>(var)] |= literal > 0 ? 1 : 2;
      activity[static_cast<std::size_t>(var)] += static_cast<double>(weight);
      polarity_bias[static_cast<std::size_t>(var)] +=
          literal > 0 ? static_cast<std::int64_t>(weight)
                      : -static_cast<std::int64_t>(weight);
      phases[static_cast<std::size_t>(var)] =
          polarity_bias[static_cast<std::size_t>(var)] >= 0 ? 1 : -1;
    }
    const int id = attach_clause(row, false);
    if (id >= 0 && clauses[static_cast<std::size_t>(id)].lits.size() == 1) {
      if (!enqueue(clauses[static_cast<std::size_t>(id)].lits[0], id)) {
        root_conflict = true;
      }
    }
  }

  int propagate() {
    while (qhead < trail.size()) {
      const int assigned = trail[qhead++];
      ++stats.propagations;
      auto &watching = watches[watch_index(-assigned)];
      std::size_t write = 0;
      for (std::size_t read = 0; read < watching.size(); ++read) {
        const int clause_id = watching[read];
        const auto watched = watched_literals[static_cast<std::size_t>(clause_id)];
        const int false_slot = watched.first == -assigned ? 0
            : watched.second == -assigned ? 1 : -1;
        if (false_slot < 0) continue;
        const int other_literal = false_slot == 0 ? watched.second : watched.first;
        if (literal_value(other_literal) > 0) {
          watching[write++] = clause_id;
          continue;
        }
        Clause &clause = clauses[static_cast<std::size_t>(clause_id)];
        if (clause.deleted) continue;
        const int other_pos = false_slot == 0 ? clause.watch1 : clause.watch0;

        int replacement = -1;
        for (int index = 0; index < static_cast<int>(clause.lits.size()); ++index) {
          if (index == other_pos ||
              index == (false_slot == 0 ? clause.watch0 : clause.watch1)) {
            continue;
          }
          if (literal_value(clause.lits[static_cast<std::size_t>(index)]) >= 0) {
            replacement = index;
            break;
          }
        }
        if (replacement >= 0) {
          const int replacement_literal = clause.lits[static_cast<std::size_t>(replacement)];
          if (false_slot == 0) {
            clause.watch0 = replacement;
            watched_literals[static_cast<std::size_t>(clause_id)].first = replacement_literal;
          } else {
            clause.watch1 = replacement;
            watched_literals[static_cast<std::size_t>(clause_id)].second = replacement_literal;
          }
          watches[watch_index(replacement_literal)].push_back(clause_id);
          continue;
        }

        watching[write++] = clause_id;
        const int other_value = literal_value(other_literal);
        if (other_value < 0 || !enqueue(other_literal, clause_id)) {
          while (++read < watching.size()) watching[write++] = watching[read];
          watching.resize(write);
          return clause_id;
        }
      }
      watching.resize(write);
    }
    return -1;
  }

  bool heap_before(int left, int right) const {
    const double a = activity[static_cast<std::size_t>(left)];
    const double b = activity[static_cast<std::size_t>(right)];
    return a != b ? a > b : left < right;
  }

  void sift_heap_up(std::size_t position) {
    const int var = variable_heap[position];
    while (position > 0) {
      const std::size_t parent = (position - 1) / 2;
      const int parent_var = variable_heap[parent];
      if (!heap_before(var, parent_var)) break;
      variable_heap[position] = parent_var;
      heap_positions[static_cast<std::size_t>(parent_var)] = static_cast<int>(position);
      position = parent;
    }
    variable_heap[position] = var;
    heap_positions[static_cast<std::size_t>(var)] = static_cast<int>(position);
  }

  void sift_heap_down(std::size_t position) {
    const int var = variable_heap[position];
    while (2 * position + 1 < variable_heap.size()) {
      std::size_t child = 2 * position + 1;
      if (child + 1 < variable_heap.size() &&
          heap_before(variable_heap[child + 1], variable_heap[child])) {
        ++child;
      }
      const int child_var = variable_heap[child];
      if (!heap_before(child_var, var)) break;
      variable_heap[position] = child_var;
      heap_positions[static_cast<std::size_t>(child_var)] = static_cast<int>(position);
      position = child;
    }
    variable_heap[position] = var;
    heap_positions[static_cast<std::size_t>(var)] = static_cast<int>(position);
  }

  void push_heap(int var) {
    const auto index = static_cast<std::size_t>(var);
    if (heap_positions[index] < 0) {
      heap_positions[index] = static_cast<int>(variable_heap.size());
      variable_heap.push_back(var);
    }
    sift_heap_up(static_cast<std::size_t>(heap_positions[index]));
  }

  int pop_heap() {
    const int var = variable_heap.front();
    const int last = variable_heap.back();
    variable_heap.pop_back();
    heap_positions[static_cast<std::size_t>(var)] = -1;
    if (!variable_heap.empty()) {
      variable_heap[0] = last;
      sift_heap_down(0);
    }
    return var;
  }

  void assign_pure_literals() {
    for (int var = 1; var <= nvars; ++var) {
      const auto signs = occurs[static_cast<std::size_t>(var)];
      if (signs != 1 && signs != 2) continue;
      if (!enqueue(signs == 1 ? var : -var, -1)) {
        throw std::logic_error("pure literal conflicts with initial assignment");
      }
    }
  }

  void initialize_heap() {
    for (int var = 1; var <= nvars; ++var) {
      const auto index = static_cast<std::size_t>(var);
      if (occurs[index] && !values[index]) push_heap(var);
    }
  }

  void rebuild_heap() {
    variable_heap.clear();
    std::fill(heap_positions.begin(), heap_positions.end(), -1);
    for (int var = 1; var <= nvars; ++var) {
      const auto index = static_cast<std::size_t>(var);
      if (values[index] == 0 && occurs[index]) {
        heap_positions[index] = static_cast<int>(variable_heap.size());
        variable_heap.push_back(var);
      }
    }
    // Rescaling can collapse distinct activities into ties through underflow.
    // Rebuild using both the rounded activities and the variable-ID tie break.
    for (std::size_t index = variable_heap.size() / 2; index > 0; --index) {
      sift_heap_down(index - 1);
    }
  }

  void bump_variable(int var) {
    activity[static_cast<std::size_t>(var)] += var_increment;
    if (activity[static_cast<std::size_t>(var)] > 1e100) {
      for (int index = 1; index <= nvars; ++index) {
        activity[static_cast<std::size_t>(index)] *= 1e-100;
      }
      rebuild_heap();
      var_increment *= 1e-100;
    } else if (heap_positions[static_cast<std::size_t>(var)] >= 0) {
      sift_heap_up(static_cast<std::size_t>(heap_positions[static_cast<std::size_t>(var)]));
    }
  }

  void decay_activity() { var_increment /= var_decay; }

  void rebuild_watches() {
    watches.assign(static_cast<std::size_t>(2 * nvars), {});
    for (int id = 0; id < static_cast<int>(clauses.size()); ++id) {
      Clause &clause = clauses[static_cast<std::size_t>(id)];
      if (clause.deleted) continue;
      if (clause.lits.empty()) throw std::logic_error("active empty clause");
      if (clause.watch0 < 0 || clause.watch0 >= static_cast<int>(clause.lits.size())) {
        clause.watch0 = 0;
      }
      if (clause.watch1 < 0 || clause.watch1 >= static_cast<int>(clause.lits.size())) {
        clause.watch1 = clause.lits.size() > 1 ? 1 : 0;
      }
      watched_literals[static_cast<std::size_t>(id)] = {
          clause.lits[static_cast<std::size_t>(clause.watch0)],
          clause.lits[static_cast<std::size_t>(clause.watch1)]};
      watches[watch_index(clause.lits[static_cast<std::size_t>(clause.watch0)])]
          .push_back(id);
      if (clause.watch1 != clause.watch0) {
        watches[watch_index(clause.lits[static_cast<std::size_t>(clause.watch1)])]
            .push_back(id);
      }
    }
  }

  void reduce_database() {
    std::vector<std::uint8_t> locked(clauses.size(), 0);
    for (int var = 1; var <= nvars; ++var) {
      const int reason = reasons[static_cast<std::size_t>(var)];
      if (reason >= 0) locked[static_cast<std::size_t>(reason)] = 1;
    }
    std::vector<int> candidates;
    for (int id = 0; id < static_cast<int>(clauses.size()); ++id) {
      const Clause &clause = clauses[static_cast<std::size_t>(id)];
      if (clause.learned && !clause.deleted && clause.lbd > 2
          && !locked[static_cast<std::size_t>(id)] && clause.lits.size() > 2) {
        candidates.push_back(id);
      }
    }
    if (candidates.size() < 32) return;
    std::sort(candidates.begin(), candidates.end(), [&](int left, int right) {
      const Clause &a = clauses[static_cast<std::size_t>(left)];
      const Clause &b = clauses[static_cast<std::size_t>(right)];
      if (a.lbd != b.lbd) return a.lbd > b.lbd;
      if (a.activity != b.activity) return a.activity < b.activity;
      if (a.lits.size() != b.lits.size()) return a.lits.size() > b.lits.size();
      return left < right;
    });
    const std::size_t remove = candidates.size() / 2;
    for (std::size_t index = 0; index < remove; ++index) {
      Clause &clause = clauses[static_cast<std::size_t>(candidates[index])];
      clause.deleted = true;
      watched_literals[static_cast<std::size_t>(candidates[index])] = {0, 0};
      // The proof still references these immutable literals by clause ID.
      ++stats.deleted_clauses;
    }
    ++stats.reductions;
    rebuild_watches();
  }

  bool redundant_literal(
      int literal, const std::vector<std::uint8_t> &allowed_levels,
      std::vector<int> &stack, std::vector<int> &touched) {
    stack.clear();
    const std::size_t first = touched.size();
    const auto rollback = [&] {
      for (std::size_t index = first; index < touched.size(); ++index) {
        seen[static_cast<std::size_t>(touched[index])] = 0;
      }
      touched.resize(first);
    };
    stack.push_back(variable(literal));
    while (!stack.empty()) {
      const int current = stack.back();
      stack.pop_back();
      const int reason_id = reasons[static_cast<std::size_t>(current)];
      if (reason_id < 0) {
        rollback();
        return false;
      }
      const Clause &reason = clauses[static_cast<std::size_t>(reason_id)];
      if (reason.deleted) throw std::logic_error("deleted clause remained a reason");
      for (const int candidate : reason.lits) {
        const int var = variable(candidate);
        if (var == current) continue;
        const int level = levels[static_cast<std::size_t>(var)];
        if (level == 0 || seen[static_cast<std::size_t>(var)]) continue;
        if (level >= static_cast<int>(allowed_levels.size())
            || !allowed_levels[static_cast<std::size_t>(level)]
            || reasons[static_cast<std::size_t>(var)] < 0) {
          rollback();
          return false;
        }
        seen[static_cast<std::size_t>(var)] = 1;
        touched.push_back(var);
        stack.push_back(var);
      }
    }
    return true;  // Reuse proved dependencies until this conflict is finished.
  }

  void analyze(int conflict_id, std::vector<int> &learned,
               int &backtrack_level, int &learned_lbd) {
    learned.clear();
    learned.push_back(0);
    int open_at_current_level = 0;
    int resolved_literal = 0;
    int trail_index = static_cast<int>(trail.size()) - 1;
    int clause_id = conflict_id;
    std::vector<int> touched;

    do {
      Clause &clause = clauses[static_cast<std::size_t>(clause_id)];
      clause.activity += 1.0;
      for (const int literal : clause.lits) {
        const int var = variable(literal);
        if (resolved_literal && var == variable(resolved_literal)) continue;
        if (seen[static_cast<std::size_t>(var)] || levels[static_cast<std::size_t>(var)] == 0) {
          continue;
        }
        seen[static_cast<std::size_t>(var)] = 1;
        touched.push_back(var);
        bump_variable(var);
        if (levels[static_cast<std::size_t>(var)] == decision_level()) {
          ++open_at_current_level;
        } else {
          learned.push_back(literal);
        }
      }
      while (trail_index >= 0 &&
             !seen[static_cast<std::size_t>(variable(trail[static_cast<std::size_t>(trail_index)]))]) {
        --trail_index;
      }
      if (trail_index < 0) throw std::logic_error("conflict analysis lost UIP");
      resolved_literal = trail[static_cast<std::size_t>(trail_index--)];
      const int resolved_var = variable(resolved_literal);
      seen[static_cast<std::size_t>(resolved_var)] = 0;
      --open_at_current_level;
      clause_id = reasons[static_cast<std::size_t>(resolved_var)];
    } while (open_at_current_level > 0);

    learned[0] = -resolved_literal;
    seen[static_cast<std::size_t>(variable(learned[0]))] = 1;
    std::vector<std::uint8_t> allowed_levels(
        static_cast<std::size_t>(decision_level() + 1), 0);
    for (std::size_t index = 1; index < learned.size(); ++index) {
      const int level = levels[static_cast<std::size_t>(variable(learned[index]))];
      if (level > 0) allowed_levels[static_cast<std::size_t>(level)] = 1;
    }
    std::vector<int> minimize_stack;
    std::size_t write = 1;
    for (std::size_t index = 1; index < learned.size(); ++index) {
      const int literal = learned[index];
      const int var = variable(literal);
      if (reasons[static_cast<std::size_t>(var)] >= 0
          && redundant_literal(literal, allowed_levels, minimize_stack, touched)) {
        continue;
      }
      learned[write++] = literal;
    }
    learned.resize(write);

    backtrack_level = 0;
    if (learned.size() > 1) {
      std::size_t best = 1;
      for (std::size_t index = 2; index < learned.size(); ++index) {
        if (levels[static_cast<std::size_t>(variable(learned[index]))] >
            levels[static_cast<std::size_t>(variable(learned[best]))]) {
          best = index;
        }
      }
      std::swap(learned[1], learned[best]);
      backtrack_level = levels[static_cast<std::size_t>(variable(learned[1]))];
    }
    std::fill(allowed_levels.begin(), allowed_levels.end(), 0);
    learned_lbd = 0;
    for (const int literal : learned) {
      const int level = levels[static_cast<std::size_t>(variable(literal))];
      if (level > 0 && !allowed_levels[static_cast<std::size_t>(level)]) {
        allowed_levels[static_cast<std::size_t>(level)] = 1;
        ++learned_lbd;
      }
    }
    learned_lbd = std::max(learned_lbd, 1);
    for (const int var : touched) seen[static_cast<std::size_t>(var)] = 0;
    decay_activity();
  }

  void backtrack(int target_level) {
    if (decision_level() <= target_level) return;
    const std::size_t target = static_cast<std::size_t>(trail_limits[static_cast<std::size_t>(target_level)]);
    for (std::size_t index = trail.size(); index > target; --index) {
      const int var = variable(trail[index - 1]);
      values[static_cast<std::size_t>(var)] = 0;
      levels[static_cast<std::size_t>(var)] = 0;
      reasons[static_cast<std::size_t>(var)] = -1;
      push_heap(var);
    }
    trail.resize(target);
    trail_limits.resize(static_cast<std::size_t>(target_level));
    qhead = trail.size();
  }

  bool has_choice_clauses() const {
    bool choices = false, exclusions = false;
    for (const auto &clause : clauses) {
      const auto &row = clause.lits;
      if (row.size() == 2 && row[0] < 0 && row[1] < 0) {
        exclusions = true;
      } else if (row.size() >= 3 && std::all_of(row.begin(), row.end(), [](int lit) { return lit > 0; })) {
        choices = true;
      } else {
        return false;
      }
    }
    return choices && exclusions;
  }

  int choose_variable() {
    while (!variable_heap.empty()) {
      const int var = pop_heap();
      if (values[static_cast<std::size_t>(var)] == 0) return var;
    }
    return 0;
  }

  bool prove_parity_conflict(std::uint64_t literal_room) {
    const auto steps = plan_parity_proof(conflicting_parity_equations(clauses),
        std::min<std::size_t>(8192, max_native_clauses - clauses.size()),
        std::min<std::uint64_t>(65536, literal_room));
    if (steps.empty()) return false;
    // Emit only after the complete proof fits. Each row uses original variables.
    for (const auto &step : steps) {
      const auto &vars = step.sum.vars;
      std::vector<int> clause;
      clause.reserve(vars.size() + step.common.size() - 1);
      clause.resize(vars.size());
      for (unsigned assignment = 0; assignment < (1u << vars.size()); ++assignment) {
        bool odd = false;
        for (std::size_t i = 0; i < vars.size(); ++i) {
          const bool value = (assignment >> i) & 1u;
          odd ^= value;
          clause[i] = value ? -vars[i] : vars[i];
        }
        if (odd == step.sum.odd) continue;
        // Negating the row forces each remaining common variable through the
        // longer blockers. The two parent equations then force opposite units.
        for (std::size_t depth = step.common.size() - 1; depth > 0; --depth) {
          for (unsigned bits = 0; bits < (1u << (depth - 1)); ++bits) {
            for (std::size_t i = 0; i + 1 < depth; ++i) {
              clause.push_back((bits >> i) & 1u ? -step.common[i] : step.common[i]);
            }
            clause.push_back(step.common[depth - 1]);
            add_clause(clause, true);
            clause.resize(vars.size());
          }
        }
        add_clause(clause, true);
      }
    }
    return true;
  }

  int solve(std::uint64_t max_conflicts,
            std::uint64_t max_learned_literals) {
    if (root_conflict) {
      proof_clause_ids.push_back(-1);
      return 20;
    }
    int conflict = propagate();
    if (conflict >= 0) {
      proof_clause_ids.push_back(-1);
      return 20;
    }

    int next_positive = has_choice_clauses() ? 1 : 0;
    auto color_hints = next_positive ? std::vector<int>{} : encoded_color_decisions(nvars, clauses);
    RestartHistory restart_history;
    std::uint64_t next_reduction = 512;
    std::uint64_t reduction_span = 512;
    std::vector<int> learned;
    while (true) {
      conflict = propagate();
      if (conflict >= 0) {
        next_positive = 0;  // Resume activity-based decisions after the first conflict.
        ++stats.conflicts;
        if (decision_level() == 0) {
          proof_clause_ids.push_back(-1);
          return 20;
        }
        if (stats.conflicts > max_conflicts) return 1;
        int backtrack_level = 0;
        int learned_lbd = 0;
        analyze(conflict, learned, backtrack_level, learned_lbd);
        backtrack(backtrack_level);
        if (stats.learned_literals + learned.size() > max_learned_literals) {
          return 2;
        }
        const int learned_id = add_clause(learned, true, learned_lbd);
        if (learned_id < 0 || !enqueue(learned[0], learned_id)) {
          proof_clause_ids.push_back(-1);
          return 20;
        }
        restart_history.observe(learned_lbd);
        if (stats.conflicts == 512 && stats.conflicts < max_conflicts
            && prove_parity_conflict(max_learned_literals - stats.learned_literals)) return 20;
        if (stats.conflicts >= next_reduction) {
          reduce_database();
          reduction_span = std::min<std::uint64_t>(
              reduction_span * 3 / 2, 100000);
          next_reduction += reduction_span;
        }
        if (restart_history.ready(stats.learned_clauses) && decision_level() > 0) {
          backtrack(0);
          ++stats.restarts;
          restart_history.reset_window();
        }
        continue;
      }

      int var, sign = 1;
      int preferred = 0;
      const auto pending = std::find_if(color_hints.begin(), color_hints.end(),
          [this](int lit) { return literal_value(lit) <= 0; });
      if (pending != color_hints.end()) {
        if (literal_value(*pending) < 0) color_hints.clear();  // Propagation rejected this prefix.
        else preferred = *pending;  // Retry ordinary decisions after a backjump or restart.
      }
      if (preferred) {
        var = variable(preferred);
        sign = preferred < 0 ? -1 : 1;
      } else if (next_positive) {
        while (next_positive <= nvars && (values[next_positive] || !occurs[next_positive])) ++next_positive;
        var = next_positive <= nvars ? next_positive++ : 0;
      } else {
        var = choose_variable();
        sign = phases[static_cast<std::size_t>(var)] >= 0 ? 1 : -1;
      }
      if (!var) return 10;  // All variables occurring in clauses have been assigned.
      trail_limits.push_back(static_cast<int>(trail.size()));
      ++stats.decisions;
      if (!enqueue(sign * var, -1)) throw std::logic_error("decision assignment failed");
    }
  }
};

struct EncodedResult {
  std::unique_ptr<std::uint8_t, decltype(&std::free)> data{nullptr, &std::free};
  std::size_t size = 0;
};

void add_result_words(std::size_t &size, std::size_t words) {
  if (words > (std::numeric_limits<std::size_t>::max() - size) / 4) {
    throw std::length_error("native result exceeds addressable size");
  }
  size += 4 * words;
}

void append_u32(std::uint8_t *&out, std::uint32_t value) {
  for (int shift = 0; shift < 32; shift += 8) {
    *out++ = static_cast<std::uint8_t>((value >> shift) & 0xffu);
  }
}

void append_i32(std::uint8_t *&out, std::int32_t value) {
  append_u32(out, static_cast<std::uint32_t>(value));
}

void append_u64(std::uint8_t *&out, std::uint64_t value) {
  for (int shift = 0; shift < 64; shift += 8) {
    *out++ = static_cast<std::uint8_t>((value >> shift) & 0xffu);
  }
}

EncodedResult encode_result(const Solver &solver, int status,
                            std::uint32_t original_nvars,
                            const std::vector<int> &original_variables) {
  std::size_t size = 76;
  if (status == 10) {
    if (original_nvars > std::numeric_limits<std::size_t>::max() - size) {
      throw std::length_error("native model exceeds addressable size");
    }
    size += original_nvars;
  } else if (status == 20) {
    if (solver.proof_clause_ids.size() > std::numeric_limits<std::uint32_t>::max()) {
      throw std::length_error("native proof has too many clauses");
    }
    add_result_words(size, 1);
    add_result_words(size, solver.proof_clause_ids.size());
    for (const int clause_id : solver.proof_clause_ids) {
      if (clause_id < 0) continue;
      const auto width = solver.clauses[static_cast<std::size_t>(clause_id)].lits.size();
      if (width > std::numeric_limits<std::uint32_t>::max()) {
        throw std::length_error("native proof clause is too wide");
      }
      add_result_words(size, width);
    }
  }

  EncodedResult result;
  result.data.reset(static_cast<std::uint8_t *>(std::malloc(size)));
  if (!result.data) throw std::bad_alloc();
  result.size = size;
  auto *out = result.data.get();
  std::memcpy(out, "SGC1", 4);
  out += 4;
  append_u32(out, static_cast<std::uint32_t>(status));
  append_u32(out, original_nvars);
  append_u64(out, solver.stats.decisions);
  append_u64(out, solver.stats.propagations);
  append_u64(out, solver.stats.conflicts);
  append_u64(out, solver.stats.restarts);
  append_u64(out, solver.stats.learned_clauses);
  append_u64(out, solver.stats.learned_literals);
  append_u64(out, solver.stats.reductions);
  append_u64(out, solver.stats.deleted_clauses);
  if (status == 10) {
    std::memset(out, 0, original_nvars);
    for (int var = 1; var <= solver.nvars; ++var) {
      const int original = original_variables.empty() ? var
          : original_variables[static_cast<std::size_t>(var - 1)];
      out[static_cast<std::size_t>(original - 1)] =
          solver.values[static_cast<std::size_t>(var)] > 0 ? 1 : 0;
    }
  } else if (status == 20) {
    append_u32(out, static_cast<std::uint32_t>(solver.proof_clause_ids.size()));
    for (const int clause_id : solver.proof_clause_ids) {
      if (clause_id == -1) {
        append_u32(out, 0);
        continue;
      }
      const auto &clause = solver.clauses[static_cast<std::size_t>(clause_id)].lits;
      append_u32(out, static_cast<std::uint32_t>(clause.size()));
      for (const int literal : clause) {
        const int original = original_variables.empty() ? Solver::variable(literal)
            : original_variables[static_cast<std::size_t>(Solver::variable(literal) - 1)];
        append_i32(out, literal > 0 ? original : -original);
      }
    }
  }
  return result;
}

}  // namespace

SPECTRA_EXPORT const char *spectra_g_native_signature() {
  return "SPECTRA-G native CDCL v1";
}

SPECTRA_EXPORT const char *spectra_g_native_error() { return last_error.c_str(); }

SPECTRA_EXPORT void spectra_g_native_free(void *pointer) { std::free(pointer); }

SPECTRA_EXPORT int spectra_g_native_solve(
    std::uint32_t nvars, const std::int32_t *literals, std::size_t literal_count,
    const std::uint64_t *offsets, std::size_t clause_count,
    std::uint64_t max_conflicts, std::uint64_t max_learned_literals,
    void **output, std::size_t *output_size) {
  last_error.clear();
  if (!output || !output_size) return 2;
  *output = nullptr;
  *output_size = 0;
  try {
    if (nvars > max_native_variables) {
      throw std::invalid_argument("too many variables");
    }
    if (clause_count > max_native_clauses) {
      throw std::invalid_argument("too many clauses");
    }
    if (!offsets || (literal_count && !literals)) {
      throw std::invalid_argument("null CNF buffer");
    }
    if (clause_count >= std::numeric_limits<std::size_t>::max() / sizeof(*offsets) ||
        literal_count > std::numeric_limits<std::size_t>::max() / sizeof(*literals) ||
        offsets[0] != 0 || offsets[clause_count] != literal_count) {
      throw std::invalid_argument("clause offsets differ from literal buffer");
    }
    for (std::size_t clause = 0; clause < clause_count; ++clause) {
      if (offsets[clause] > offsets[clause + 1] || offsets[clause + 1] > literal_count) {
        throw std::invalid_argument("clause offsets are not monotonic");
      }
    }
    for (std::size_t index = 0; index < literal_count; ++index) {
      const int literal = literals[index];
      if (!literal || literal == std::numeric_limits<int>::min() ||
          Solver::variable(literal) > static_cast<int>(nvars)) {
        throw std::invalid_argument("literal outside declared variable range");
      }
    }
    std::vector<int> original_variables;
    std::vector<int> compact_literals;
    const bool compact = nvars && literal_count <= nvars / 4;  // At least 75% unused.
    if (compact) {
      original_variables.reserve(literal_count);
      for (std::size_t index = 0; index < literal_count; ++index) {
        const int literal = literals[index];
        original_variables.push_back(Solver::variable(literal));
      }
      std::sort(original_variables.begin(), original_variables.end());
      original_variables.erase(std::unique(original_variables.begin(), original_variables.end()),
                               original_variables.end());
      compact_literals.reserve(literal_count);
      for (std::size_t index = 0; index < literal_count; ++index) {
        const int literal = literals[index];
        const int variable = static_cast<int>(std::lower_bound(
            original_variables.begin(), original_variables.end(), Solver::variable(literal))
            - original_variables.begin()) + 1;
        compact_literals.push_back(literal > 0 ? variable : -variable);
      }
    }
    const int empty_literal = 0;
    const int *input = literal_count ? (compact ? compact_literals.data() : literals)
                                    : &empty_literal;
    Solver solver(compact ? static_cast<int>(original_variables.size()) : static_cast<int>(nvars));
    for (std::size_t clause = 0; clause < clause_count && !solver.root_conflict; ++clause) {
      const std::uint64_t begin = offsets[clause];
      const std::uint64_t end = offsets[clause + 1];
      // The validated input stays alive through search and proof serialization.
      solver.add_initial(input + begin, input + end, true);
    }
    if (!solver.root_conflict) {
      solver.assign_pure_literals();
      solver.initialize_heap();
    }
    const int status = solver.solve(max_conflicts, max_learned_literals);
    auto encoded = encode_result(solver, status, nvars, original_variables);
    *output_size = encoded.size;
    *output = encoded.data.release();
    return 0;
  } catch (const std::exception &error) {
    last_error = error.what();
    return 1;
  } catch (...) {
    last_error = "unknown native exception";
    return 1;
  }
}

namespace {

void check_offsets(const std::int32_t *literals, std::size_t literal_count,
                   const std::uint64_t *offsets, std::size_t clause_count,
                   const std::string &kind) {
  if (!offsets || (literal_count && !literals)) {
    throw std::invalid_argument("null " + kind + " input buffer");
  }
  if (clause_count >= std::numeric_limits<std::size_t>::max() / sizeof(*offsets) ||
      literal_count > std::numeric_limits<std::size_t>::max() / sizeof(*literals) ||
      offsets[0] != 0 || offsets[clause_count] != literal_count) {
    throw std::invalid_argument(kind + " offsets differ from literal buffer");
  }
  for (std::size_t index = 0; index < clause_count; ++index) {
    if (offsets[index] > offsets[index + 1] || offsets[index + 1] > literal_count) {
      throw std::invalid_argument(kind + " offsets are not monotonic");
    }
  }
}

std::vector<int> read_rup_row(std::uint32_t nvars, const std::int32_t *literals,
                             std::uint64_t begin, std::uint64_t end) {
  std::vector<int> row;
  int previous = 0;
  for (std::uint64_t index = begin; index < end; ++index) {
    const std::int64_t literal = literals[index];
    if (!literal || literal < -static_cast<std::int64_t>(nvars) ||
        literal > static_cast<std::int64_t>(nvars)) {
      throw std::invalid_argument("RUP literal outside declared range");
    }
    const int variable = static_cast<int>(literal < 0 ? -literal : literal);
    if (variable <= previous) {
      throw std::invalid_argument("RUP row must have increasing distinct variables");
    }
    previous = variable;
    row.push_back(static_cast<int>(literal));
  }
  return row;
}

class RUPReplay {
  std::vector<std::vector<int>> clauses;
  std::unordered_map<int, std::vector<std::size_t>> watches;
  std::vector<int> units;
  std::vector<std::int8_t> values;
  std::vector<int> queue;
  bool root_conflict = false;

  int value(int literal) const {
    const int variable = literal < 0 ? -literal : literal;
    const int assigned = values[static_cast<std::size_t>(variable)];
    return literal > 0 ? assigned : -assigned;
  }

  bool enqueue(int literal) {
    const int assigned = value(literal);
    if (assigned) return assigned > 0;
    const int variable = literal < 0 ? -literal : literal;
    values[static_cast<std::size_t>(variable)] = literal > 0 ? 1 : -1;
    queue.push_back(literal);
    return true;
  }

 public:
  explicit RUPReplay(std::uint32_t nvars)
      : values(static_cast<std::size_t>(nvars) + 1, 0) {}

  void append(std::vector<int> row) {
    if (root_conflict) return;
    if (row.empty()) {
      root_conflict = true;
    } else if (row.size() == 1) {
      units.push_back(row[0]);
    } else {
      const std::size_t id = clauses.size();
      watches[row[0]].push_back(id);
      watches[row[1]].push_back(id);
      clauses.push_back(std::move(row));
    }
  }

  void append_original(std::vector<int> row) {
    if (!root_conflict && row.size() == 1) {
      const int literal = row[0];
      if (value(literal) < 0) {
        root_conflict = true;
        return;
      }
      const int variable = literal < 0 ? -literal : literal;
      values[static_cast<std::size_t>(variable)] = literal > 0 ? 1 : -1;
    }
    append(std::move(row));
  }

  bool conflict(const std::vector<int> &denied) {
    if (root_conflict) return true;
    std::fill(values.begin(), values.end(), 0);
    queue.clear();
    for (const int literal : denied) {
      if (!enqueue(-literal)) return true;
    }
    for (const int literal : units) {
      if (!enqueue(literal)) return true;
    }
    for (std::size_t cursor = 0; cursor < queue.size(); ++cursor) {
      const int falsified = -queue[cursor];
      const auto found = watches.find(falsified);
      if (found == watches.end()) continue;
      auto &watched = found->second;
      std::size_t index = 0;
      while (index < watched.size()) {
        const std::size_t id = watched[index];
        auto &row = clauses[id];
        if (row[0] == falsified) std::swap(row[0], row[1]);
        if (row[1] != falsified) throw std::logic_error("RUP watch differs");
        const int other = row[0];
        if (value(other) > 0) {
          ++index;
          continue;
        }
        bool moved = false;
        for (std::size_t offset = 2; offset < row.size(); ++offset) {
          const int literal = row[offset];
          if (value(literal) >= 0) {
            std::swap(row[1], row[offset]);
            watches[literal].push_back(id);
            watched[index] = watched.back();
            watched.pop_back();
            moved = true;
            break;
          }
        }
        if (!moved) {
          if (!enqueue(other)) return true;
          ++index;
        }
      }
    }
    return false;
  }
};

}  // namespace

SPECTRA_EXPORT int spectra_g_native_verify_drup(
    std::uint32_t nvars, const std::int32_t *original_literals,
    std::size_t original_literal_count, const std::uint64_t *original_offsets,
    std::size_t original_clause_count, const std::int32_t *proof_literals,
    std::size_t proof_literal_count, const std::uint64_t *proof_offsets,
    std::size_t proof_clause_count) {
  last_error.clear();
  try {
    if (nvars > max_native_variables) throw std::invalid_argument("too many RUP variables");
    check_offsets(original_literals, original_literal_count, original_offsets, original_clause_count, "RUP");
    check_offsets(proof_literals, proof_literal_count, proof_offsets, proof_clause_count, "RUP");
    if (!proof_clause_count) return 0;
    RUPReplay database(nvars);
    for (std::size_t index = 0; index < original_clause_count; ++index) {
      database.append_original(read_rup_row(
          nvars, original_literals, original_offsets[index], original_offsets[index + 1]));
    }
    for (std::size_t index = 0; index < proof_clause_count; ++index) {
      auto row = read_rup_row(nvars, proof_literals, proof_offsets[index], proof_offsets[index + 1]);
      if (row.empty() && index + 1 != proof_clause_count) return 0;
      if (!database.conflict(row)) return 0;
      if (index + 1 == proof_clause_count) return row.empty() ? 1 : 0;
      database.append(std::move(row));
    }
    return 0;
  } catch (const std::exception &error) {
    last_error = error.what();
    return -1;
  } catch (...) {
    last_error = "unknown native RUP exception";
    return -1;
  }
}

namespace {

using Domain = std::uint64_t;  // One bit per assignment to a group of at most six variables.

int domain_size(Domain values) {
  return static_cast<int>(std::bitset<64>(values).count());
}

int first_value(Domain values) {
  return domain_size((values & -values) - 1);
}

struct DomainEdge {
  int left, right;
  std::array<Domain, 64> forward{}, reverse{};
  unsigned weight = 1;
};

class DomainSearch {
  static constexpr int max_choices = 512, max_columns = 256;
  using Choices = std::bitset<max_choices>;
  using Columns = std::bitset<max_columns>;

  const std::uint64_t limit;
  bool exhausted = false;
  std::vector<Domain> domains;
  std::vector<DomainEdge> edges;
  std::vector<std::vector<int>> incident;

  bool spend(std::uint64_t amount) {
    if (amount > limit - work) {
      exhausted = true;
      return false;
    }
    work += amount;
    return true;
  }

  bool propagate(std::vector<Domain> &live, int changed) {
    std::deque<int> queue;
    std::vector<bool> queued(live.size());
    auto enqueue = [&](int id) {
      if (!queued[id]) {
        queued[id] = true;
        queue.push_back(id);
      }
    };
    if (changed >= 0) enqueue(changed);
    else for (int id = 0; id < static_cast<int>(live.size()); ++id) {
      if (!live[id]) return false;
      enqueue(id);
    }
    while (!queue.empty()) {
      const int src = queue.front();
      queue.pop_front();
      queued[src] = false;
      for (int index : incident[src]) {
        auto &edge = edges[index];
        const bool forward = src == edge.left;
        const int dest = forward ? edge.right : edge.left;
        const auto &support = forward ? edge.reverse : edge.forward;
        const Domain before = live[dest];
        if (!spend(domain_size(before))) return false;
        for (Domain choices = before; choices; choices &= choices - 1) {
          if (!(support[first_value(choices)] & live[src])) live[dest] &= ~(choices & -choices);
        }
        if (!live[dest]) {
          if (edge.weight < (1u << 20)) ++edge.weight;
          return false;
        }
        if (live[dest] != before) enqueue(dest);
      }
    }
    return true;
  }

  bool search(std::vector<Domain> &live, int changed) {
    if (!spend(1) || !propagate(live, changed)) return false;
    int branch = -1, best_size = 0;
    std::uint64_t best_weight = 1;
    for (int id = 0; id < static_cast<int>(live.size()); ++id) {
      const int size = domain_size(live[id]);
      if (size <= 1) continue;
      if (!spend(1 + incident[id].size())) return false;
      std::uint64_t weight = 0;
      for (int index : incident[id]) {
        const auto &edge = edges[index];
        if (domain_size(live[id == edge.left ? edge.right : edge.left]) > 1) weight += edge.weight;
      }
      weight = std::max<std::uint64_t>(weight, 1);
      if (branch < 0 || size * best_weight < best_size * weight ||
          (size * best_weight == best_size * weight && size < best_size)) {
        branch = id;
        best_size = size;
        best_weight = weight;
      }
    }
    if (branch < 0) return true;
    std::vector<std::pair<int, int>> order;
    for (Domain choices = live[branch]; choices; choices &= choices - 1) {
      if (!spend(1 + incident[branch].size())) return false;
      const int value = first_value(choices);
      int support = 0;
      for (int index : incident[branch]) {
        const auto &edge = edges[index];
        const bool forward = branch == edge.left;
        support += domain_size((forward ? edge.forward[value] : edge.reverse[value]) &
                               live[forward ? edge.right : edge.left]);
      }
      order.emplace_back(-support, value);
    }
    std::sort(order.begin(), order.end());
    for (const auto &choice : order) {
      auto child = live;
      child[branch] = Domain{1} << choice.second;
      if (search(child, branch)) {
        live.swap(child);
        return true;
      }
      if (exhausted) break;
    }
    return false;
  }

  bool find_overlapping_cover(const std::vector<Choices> &columns, const std::vector<Columns> &covers,
                              std::vector<Choices> &exclusions, const Choices &available,
                              const Columns &required, Choices &selected) {
    const int nvars = static_cast<int>(covers.size());
    const auto column_count = columns.size();
    constexpr unsigned mask_words = (max_columns + 63) / 64;
    if (exhausted || !spend(nvars * (nvars + 8 * mask_words))) return false;
    for (int v = 0; v < nvars; ++v) {
      exclusions[v].set(v);
      exclusions[v] &= available;
    }

    std::minstd_rand random(1);
    std::vector<int> group(nvars, -1), chosen;
    std::size_t capacity = 0;
    for (int v = 0; v < nvars; ++v) {
      if (!available.test(v) || group[v] >= 0) continue;
      int pick = v, members = 0;
      std::size_t widest = 0;
      for (int w = 0; w < nvars; ++w) {
        if (!exclusions[v].test(w)) continue;
        if (exclusions[w] != exclusions[v]) return false;
        group[w] = static_cast<int>(chosen.size());
        widest = std::max(widest, covers[w].count());
        ++members;
        if (random() % members == 0) pick = w;
      }
      chosen.push_back(pick);
      capacity += widest;
    }
    if (capacity <= column_count) return false;  // Any cover would already be exact.

    for (int step = 0; step < 4096; ++step) {
      if (!spend(column_count + mask_words * (4 * chosen.size() + 8 * nvars))) return false;
      Columns seen, multiple;
      for (int v : chosen) {
        multiple |= seen & covers[v];
        seen |= covers[v];
      }
      const Columns missing = required & ~seen;
      if (missing.none()) {
        for (int v : chosen) selected.set(v);
        return true;
      }
      std::size_t c = random() % column_count;
      while (!missing.test(c)) c = (c + 1) % column_count;
      const auto unique = seen & ~multiple;
      const bool perturb = random() % 10 == 0;
      int pick = -1, best = -max_columns - 1, ties = 0;
      for (int v = 0; v < nvars; ++v) {
        if (!columns[c].test(v) || group[v] < 0) continue;
        const auto &old = covers[chosen[group[v]]];
        const int gain = perturb ? 0 : static_cast<int>((missing & covers[v]).count()) -
                                        static_cast<int>((unique & old & ~covers[v]).count());
        if (gain > best) {
          best = gain;
          pick = v;
          ties = 1;
        } else if (gain == best && random() % ++ties == 0) {
          pick = v;
        }
      }
      if (pick < 0) return false;
      chosen[group[pick]] = pick;
    }
    return false;
  }

 public:
  std::uint64_t work = 0;
  explicit DomainSearch(std::uint64_t budget) : limit(budget) {}

  bool find(int nvars, const std::int32_t *literals, std::size_t literal_count,
            const std::uint64_t *offsets, std::size_t clause_count, std::uint8_t *model) {
    if (!spend(literal_count + clause_count)) return false;
    std::vector<int> parent(nvars + 1);
    std::iota(parent.begin(), parent.end(), 0);
    auto root = [&](int v) {
      while (v != parent[v]) {
        parent[v] = parent[parent[v]];
        v = parent[v];
      }
      return v;
    };
    std::vector<bool> present(nvars + 1);
    for (std::size_t i = 0; i < literal_count; ++i) {
      const int lit = literals[i];
      if (lit < -nvars || lit > nvars || !lit) throw std::invalid_argument("domain literal outside declared range");
      present[std::abs(lit)] = true;
    }
    for (std::size_t i = 0; i < clause_count; ++i) {
      if (offsets[i + 1] - offsets[i] == 2) {
        const auto start = offsets[i];
        parent[root(std::abs(literals[start]))] = root(std::abs(literals[start + 1]));
      }
    }

    std::vector<int> root_group(nvars + 1, -1), group(nvars + 1, -1), bit(nvars + 1), widths;
    for (int v = 1; v <= nvars; ++v) {
      if (!present[v]) continue;
      int &id = root_group[root(v)];
      if (id < 0) {
        if (widths.size() == 64) return false;
        id = static_cast<int>(widths.size());
        widths.push_back(0);
      }
      if (widths[id] == 6) return false;
      group[v] = id;
      bit[v] = widths[id]++;
    }
    const int groups = static_cast<int>(widths.size());
    std::vector<std::array<Domain, 6>> ones(groups);
    for (int id = 0; id < groups; ++id) {
      const int values = 1 << widths[id];
      domains.push_back(values == 64 ? ~Domain{0} : (Domain{1} << values) - 1);
      for (int value = 0; value < values; ++value)
        for (int pos = 0; pos < widths[id]; ++pos)
          if (value & (1 << pos)) ones[id][pos] |= Domain{1} << value;
    }
    const auto all = domains;
    incident.resize(groups);
    std::vector<int> indices(groups * groups, -1);
    for (std::size_t i = 0; i < clause_count; ++i) {
      int a = -1, b = -1;
      Domain bad_a = ~Domain{0}, bad_b = ~Domain{0};
      for (auto j = offsets[i]; j < offsets[i + 1]; ++j) {
        const int lit = literals[j], v = std::abs(lit), id = group[v];
        const Domain truth = ones[id][bit[v]];
        const Domain falsifies = lit < 0 ? truth : (all[id] & ~truth);
        if (a < 0 || a == id) { a = id; bad_a &= falsifies; }
        else if (b < 0 || b == id) { b = id; bad_b &= falsifies; }
        else return false;
      }
      if (a < 0) return false;
      if (b < 0) { domains[a] &= ~bad_a; continue; }
      if (!bad_a || !bad_b) continue;
      if (b < a) { std::swap(a, b); std::swap(bad_a, bad_b); }
      int &index = indices[a * groups + b];
      if (index < 0) {
        if (edges.size() == 1024) return false;
        index = static_cast<int>(edges.size());
        edges.push_back({a, b});
        edges.back().forward.fill(all[b]);
        edges.back().reverse.fill(all[a]);
        incident[a].push_back(index);
        incident[b].push_back(index);
      }
      if (!spend(domain_size(bad_a) + domain_size(bad_b))) return false;
      auto &edge = edges[index];
      // Exactly the pairs in bad_a x bad_b falsify this clause.
      for (Domain vals = bad_a; vals; vals &= vals - 1) edge.forward[first_value(vals)] &= ~bad_b;
      for (Domain vals = bad_b; vals; vals &= vals - 1) edge.reverse[first_value(vals)] &= ~bad_a;
    }
    if (!search(domains, -1)) return false;
    for (int v = 1; v <= nvars; ++v)
      model[v - 1] = present[v] ? (first_value(domains[group[v]]) >> bit[v]) & 1 : 0;
    return true;
  }

  bool find_cover(int nvars, const std::int32_t *literals, std::size_t literal_count,
                  const std::uint64_t *offsets, std::size_t clause_count, std::uint8_t *model) {
    if (exhausted || nvars > max_choices || clause_count > 4096 || !spend(clause_count)) return false;
    std::size_t column_count = 0;
    for (std::size_t c = 0; c < clause_count; ++c) {
      const auto width = offsets[c + 1] - offsets[c];
      if (width < 2) return false;
      if (width > 2 && ++column_count > max_columns) return false;
    }
    if (!column_count || column_count == clause_count) return false;
    constexpr unsigned words = (max_choices + 63) / 64;
    if (!spend(literal_count * (words + 1) + nvars)) return false;

    std::vector<Choices> columns, incompatible(nvars), exclusions(nvars);
    std::vector<Columns> covers(nvars);
    std::vector<int> polarity(nvars);
    Choices available;
    Columns required;
    columns.reserve(column_count);
    for (std::size_t c = 0; c < clause_count; ++c) {
      if (offsets[c + 1] - offsets[c] == 2) continue;
      Choices options;
      for (auto j = offsets[c]; j < offsets[c + 1]; ++j) {
        const int lit = literals[j], v = std::abs(lit) - 1, sign = lit > 0 ? 1 : -1;
        if (polarity[v] && polarity[v] != sign) return false;
        polarity[v] = sign;
        options.set(v);
        covers[v].set(columns.size());
      }
      for (auto j = offsets[c]; j < offsets[c + 1]; ++j)
        incompatible[std::abs(literals[j]) - 1] |= options;
      available |= options;
      required.set(columns.size());
      columns.push_back(options);
    }
    for (std::size_t c = 0; c < clause_count; ++c) {
      if (offsets[c + 1] - offsets[c] != 2) continue;
      const int x = literals[offsets[c]], y = literals[offsets[c] + 1];
      const int a = std::abs(x) - 1, b = std::abs(y) - 1;
      if (polarity[a] != (x > 0 ? -1 : 1) || polarity[b] != (y > 0 ? -1 : 1)) return false;
      if (a == b) available.reset(a);
      incompatible[a].set(b);
      incompatible[b].set(a);
      exclusions[a].set(b);
      exclusions[b].set(a);
    }

    // Algorithm X tries exactly one choice per long clause, starting with the fewest options.
    Choices selected;
    const auto visit = [&](const auto &self, const Choices &live, const Columns &needed) -> bool {
      if (needed.none()) return true;
      if (!spend(nvars + column_count)) return false;
      Choices best;
      std::size_t smallest = nvars + 1;
      for (std::size_t c = 0; c < column_count; ++c) {
        if (!needed.test(c)) continue;
        if (!spend(words)) return false;
        const Choices options = live & columns[c];
        const auto count = options.count();
        if (!count) return false;
        if (count < smallest) {
          best = options;
          smallest = count;
          if (count == 1) break;
        }
      }
      for (int v = 0; v < nvars; ++v) {
        if (!best.test(v)) continue;
        if (self(self, live & ~incompatible[v], needed & ~covers[v])) {
          selected.set(v);
          return true;
        }
        if (exhausted) break;
      }
      return false;
    };
    if (!visit(visit, available, required) &&
        !find_overlapping_cover(columns, covers, exclusions, available, required, selected)) return false;
    if (!spend(literal_count + clause_count)) return false;
    for (int v = 0; v < nvars; ++v)
      model[v] = polarity[v] && (selected.test(v) == (polarity[v] > 0));
    for (std::size_t c = 0; c < clause_count; ++c) {
      if (std::none_of(literals + offsets[c], literals + offsets[c + 1],
                       [&](int lit) { return (model[std::abs(lit) - 1] != 0) == (lit > 0); })) return false;
    }
    return true;
  }
};

}  // namespace

SPECTRA_EXPORT int spectra_g_native_domain_model(
    std::uint32_t nvars, const std::int32_t *literals, std::size_t literal_count,
    const std::uint64_t *offsets, std::size_t clause_count, std::uint64_t budget,
    std::uint8_t *model, std::size_t model_size, std::uint64_t *work) {
  last_error.clear();
  try {
    if (!work || (nvars && !model) || model_size != nvars) throw std::invalid_argument("invalid domain output buffer");
    *work = 0;
    if (!budget || nvars > 4096 || clause_count > 20000 || literal_count > 200000) return 0;
    check_offsets(literals, literal_count, offsets, clause_count, "domain");
    DomainSearch search(budget);
    const bool found = search.find(static_cast<int>(nvars), literals, literal_count, offsets, clause_count, model) ||
                       search.find_cover(static_cast<int>(nvars), literals, literal_count, offsets, clause_count, model);
    *work = search.work;
    return found ? 10 : 0;
  } catch (const std::exception &error) {
    last_error = error.what();
    return -1;
  } catch (...) {
    last_error = "unknown native domain search exception";
    return -1;
  }
}

namespace {

struct RepairFactor {
  std::array<int, 3> vars{};
  int width = 0, negative = 0, mask = 0, weight = 1;
  bool not_all_equal = false;

  bool violated(int state) const { return state == 0 || (not_all_equal && state == 7); }

  int break_index(int state) const {
    // A sole true literal can break either factor. A sole false literal can also break a paired triple.
    static constexpr int index[2][8] = {
      {-1, 0, 1, -1, 2, -1, -1, -1},
      {-1, 0, 1,  2, 2,  1,  0, -1}
    };
    return index[not_all_equal][state];
  }
};

class ShortClauseRepair {
  using Key = std::array<int, 3>;
  const std::uint64_t limit;
  std::uint64_t random_state = UINT64_C(0x4324b19fab38cc27);
  std::vector<RepairFactor> factors;
  std::vector<std::vector<int>> occurrences;
  std::vector<int> index, gain, position, violated;
  std::vector<std::uint8_t> bits, best_bits;
  std::vector<std::uint64_t> last_move;
  std::size_t literal_slots = 0;
  bool only_triples = true;

  bool spend(std::uint64_t amount) {
    if (amount > limit - work) return false;
    work += amount;
    return true;
  }

  std::uint32_t random_word() {
    random_state ^= random_state >> 12;
    random_state ^= random_state << 25;
    random_state ^= random_state >> 27;
    return static_cast<std::uint32_t>((random_state * UINT64_C(2685821657736338717)) >> 32);
  }

  int below(int count) {
    return static_cast<int>((std::uint64_t(random_word()) * count) >> 32);
  }

  bool prepare(int nvars, const std::int32_t *literals, const std::uint64_t *offsets, std::size_t clauses) {
    std::vector<Key> ordered;
    std::set<Key> unique;
    index.assign(nvars + 1, 0);
    for (std::size_t i = 0; i < clauses; ++i) {
      const auto count = offsets[i + 1] - offsets[i];
      if (!count || count > 3) return false;
      Key key{};
      int width = 0;
      bool tautology = false;
      for (auto j = offsets[i]; j < offsets[i + 1]; ++j) {
        const int lit = literals[j];
        if (!lit || lit < -nvars || lit > nvars) throw std::invalid_argument("repair literal outside declared range");
        if (std::find(key.begin(), key.begin() + width, -lit) != key.begin() + width) tautology = true;
        if (std::find(key.begin(), key.begin() + width, lit) == key.begin() + width) key[width++] = lit;
      }
      if (tautology) continue;
      for (int j = 1; j < width; ++j)
        for (int k = j; k > 0 && std::abs(key[k]) < std::abs(key[k - 1]); --k) std::swap(key[k], key[k - 1]);
      if (unique.insert(key).second) {
        ordered.push_back(key);
        for (int j = 0; j < width; ++j) index[std::abs(key[j])] = 1;
      }
    }
    int active = 0;
    for (int &slot : index) if (slot) slot = ++active;
    occurrences.resize(active + 1);
    for (const auto &key : ordered) {
      // A triple and its complement require at least one true and one false literal.
      const bool paired = key[2] && unique.count(Key{-key[0], -key[1], -key[2]});
      if (paired && key[0] < 0) continue;
      if (!key[2]) only_triples = false;
      RepairFactor factor;
      factor.not_all_equal = paired;
      for (int k = 0; k < 3 && key[k]; ++k) {
        const int v = index[std::abs(key[k])];
        factor.vars[k] = v;
        factor.negative |= (key[k] < 0) << k;
        ++factor.width;
        occurrences[v].push_back(4 * static_cast<int>(factors.size()) + k);
        ++literal_slots;
      }
      factors.push_back(factor);
    }
    bits.resize(active + 1);
    gain.resize(active + 1);
    last_move.resize(active + 1);
    position.resize(factors.size());
    violated.reserve(factors.size());
    return true;
  }

  void adjust(const RepairFactor &f, int mask, int weight) {
    if (f.violated(mask)) {
      for (int k = 0; k < f.width; ++k) gain[f.vars[k]] += weight;
      return;
    }
    const int critical = f.break_index(mask);
    if (critical >= 0) gain[f.vars[critical]] -= weight;
  }

  void add_violated(int id) {
    position[id] = static_cast<int>(violated.size());
    violated.push_back(id);
  }

  void remove_violated(int id) {
    const int slot = position[id], other = violated.back();
    violated[slot] = other;
    position[other] = slot;
    violated.pop_back();
  }

  bool reset(bool near_best) {
    if (!spend(literal_slots + bits.size())) return false;
    violated.clear();
    std::fill(gain.begin(), gain.end(), 0);
    for (std::size_t v = 1; v < bits.size(); ++v)
      bits[v] = near_best ? best_bits[v] ^ (below(32) == 0) : random_word() >> 31;
    for (int id = 0; id < static_cast<int>(factors.size()); ++id) {
      auto &f = factors[id];
      f.mask = f.negative;
      f.weight = 1;
      for (int k = 0; k < f.width; ++k) f.mask ^= bits[f.vars[k]] << k;
      adjust(f, f.mask, 1);
      if (f.violated(f.mask)) add_violated(id);
    }
    return true;
  }

  int choose(const RepairFactor &f) {
    const int start = below(f.width);
    int v = f.vars[start];
    if ((random_word() & 15) == 0) return v;
    for (int j = 1; j < f.width; ++j) {
      const int other = f.vars[(start + j) % f.width];
      if (gain[other] > gain[v] || (gain[other] == gain[v] && last_move[other] < last_move[v])) v = other;
    }
    return v;
  }

  bool walk_triples() {
    random_state = UINT64_C(1588671489029392919);
    if (!reset(false)) return false;
    if (violated.empty()) return true;
    if (!spend(bits.size() + factors.size())) return false;
    std::vector<int> breaks(bits.size());
    for (const auto &f : factors) {
      const int k = f.break_index(f.mask);
      if (k >= 0) ++breaks[f.vars[k]];
    }
    std::size_t max_degree = 0;
    for (const auto &list : occurrences) max_degree = std::max(max_degree, list.size());
    if (!spend(max_degree + 1)) return false;
    std::vector<int> weight(max_degree + 1);
    for (std::size_t i = 0; i <= max_degree; ++i) {
      // Fixed-point weights for the break-only polynomial rule (Balint and Schoening, SAT 2012).
      weight[i] = std::max(1, static_cast<int>((1 << 26) / std::pow(1.0 + i, 2.3) + 0.5));
    }
    while (!violated.empty()) {
      const auto &vars = factors[violated[below(static_cast<int>(violated.size()))]].vars;
      const int first = weight[breaks[vars[0]]], second = weight[breaks[vars[1]]];
      const int draw = below(first + second + weight[breaks[vars[2]]]);
      int v = vars[2];
      if (draw < first) v = vars[0];
      else if (draw < first + second) v = vars[1];
      if (!spend(1 + occurrences[v].size())) return false;
      bits[v] ^= 1;
      for (int occurrence : occurrences[v]) {
        const int id = occurrence / 4;
        auto &f = factors[id];
        const int old = f.mask;
        const int before = f.break_index(old);
        f.mask ^= 1 << (occurrence % 4);
        const int after = f.break_index(f.mask);
        if (before >= 0) --breaks[f.vars[before]];
        else if (f.violated(old)) remove_violated(id);
        if (after >= 0) ++breaks[f.vars[after]];
        else if (f.violated(f.mask)) add_violated(id);
      }
    }
    return true;
  }

  bool penalize(bool decay) {
    if (!spend(3 * violated.size())) return false;
    for (int id : violated) {
      auto &f = factors[id];
      if (f.weight < 64) { ++f.weight; adjust(f, f.mask, 1); }
    }
    if (decay) {
      if (!spend(literal_slots)) return false;
      for (auto &f : factors) {
        const int old = f.weight;
        f.weight = 1 + (old - 1) * 3 / 4;
        if (old != f.weight) adjust(f, f.mask, f.weight - old);
      }
    }
    return true;
  }

 public:
  std::uint64_t work = 0;
  explicit ShortClauseRepair(std::uint64_t budget) : limit(budget) {}

  bool find(int nvars, const std::int32_t *literals, std::size_t literal_count,
            const std::uint64_t *offsets, std::size_t clause_count, std::uint8_t *model) {
    if (!spend(nvars + literal_count + clause_count) || !prepare(nvars, literals, offsets, clause_count)
        || !reset(false)) return false;
    const std::uint64_t patience = std::max<std::uint64_t>(131072, 192 * (bits.size() - 1));
    const std::uint64_t warmup_flips = 8 * (bits.size() - 1);
    std::uint64_t flips = 0, last_improvement = 0, restarts = 0, penalties = 0;
    std::size_t best = factors.size() + 1;
    while (!violated.empty()) {
      if (only_triples && flips == warmup_flips) {
        if (!walk_triples()) return false;
        break;
      }
      if (violated.size() < best) {
        if (!spend(bits.size())) return false;
        best = violated.size();
        best_bits = bits;
        last_improvement = flips;
      }
      if (flips - last_improvement >= patience) {
        if (!reset(++restarts % 4 != 0)) return false;
        last_improvement = flips;
        continue;
      }
      const auto &focus = factors[violated[below(static_cast<int>(violated.size()))]];
      int v = choose(focus);
      if (gain[v] <= 0 && (random_word() & 3) == 0) {
        if (!penalize(++penalties % 8192 == 0)) return false;
        v = choose(focus);
      }
      if (!spend(occurrences[v].size())) return false;
      bits[v] ^= 1;
      last_move[v] = ++flips;
      for (int occurrence : occurrences[v]) {
        const int id = occurrence / 4;
        auto &f = factors[id];
        const int old = f.mask;
        f.mask ^= 1 << (occurrence % 4);
        adjust(f, old, -f.weight);
        adjust(f, f.mask, f.weight);
        if (f.violated(old)) remove_violated(id);
        else if (f.violated(f.mask)) add_violated(id);
      }
    }
    for (int v = 1; v <= nvars; ++v) model[v - 1] = bits[index[v]];
    return true;
  }
};

}  // namespace

SPECTRA_EXPORT int spectra_g_native_repair_model(
    std::uint32_t nvars, const std::int32_t *literals, std::size_t literal_count,
    const std::uint64_t *offsets, std::size_t clause_count, std::uint64_t budget,
    std::uint8_t *model, std::size_t model_size, std::uint64_t *work) {
  last_error.clear();
  try {
    if (!work || (nvars && !model) || model_size != nvars) throw std::invalid_argument("invalid repair output buffer");
    *work = 0;
    if (!budget || nvars > 20000 || clause_count > 32768 || literal_count > 98304) return 0;
    check_offsets(literals, literal_count, offsets, clause_count, "repair");
    ShortClauseRepair search(budget);
    const bool found = search.find(static_cast<int>(nvars), literals, literal_count, offsets, clause_count, model);
    *work = search.work;
    return found ? 10 : 0;
  } catch (const std::exception &error) {
    last_error = error.what();
    return -1;
  } catch (...) {
    last_error = "unknown native repair search exception";
    return -1;
  }
}
