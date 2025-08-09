// lib/algorithms/algorithm.dart
// Lightweight, testable game recommendation core.
// Works with simple Map<String, dynamic> data to avoid model churn.

import 'dart:math' as math;

/// Public entrypoint. Pass in a list of game maps and optional user signals.
/// Each game can include (recommended but optional):
///   id:String, title:String, genre:String, tags:List<String>, authorId:String,
///   likesCount:int, playsCount:int, avgWatchSec:double, completionRate:double (0..1),
///   createdAt:DateTime
/// Missing values are treated as 0 or empty.
class RecommendationAlgorithm {
  static List<Map<String, dynamic>> recommend(
    List<Map<String, dynamic>> candidates, {
    Map<String, int>? userGenreCounts,
    List<String>? userTopTags,
    Set<String>? blockedGameIds,
    Set<String>? recentAuthorIds,
    List<String>? recentSeenTags, // for diversity penalty
    double epsilon = 0.10,
    double lambda = 0.75, // MMR tradeoff
  }) {
    if (candidates.isEmpty) return const [];

    final _blocked = blockedGameIds ?? <String>{};
    final _recentAuthors = recentAuthorIds ?? <String>{};
    final _userTags = userTopTags ?? const <String>[];
    final _recentTags = recentSeenTags ?? const <String>[];

    // De-dupe by id if present
    final pool = _dedupeById(candidates);

    final stats = _Stats.from(pool);

    double interest(Map<String, dynamic> g) {
      final genre = (g['genre'] ?? g['Genre'] ?? '').toString();
      final genreCount = (userGenreCounts ?? const {})[genre] ?? 0;
      final maxGenreCount =
          (userGenreCounts == null || userGenreCounts!.isEmpty)
          ? 1
          : userGenreCounts!.values.reduce((a, b) => a > b ? a : b);
      final genreAffinity = maxGenreCount == 0
          ? 0.0
          : genreCount / maxGenreCount;

      final tags = _stringList(g['tags'] ?? g['Tags']);
      final tagOverlap = _overlap(_userTags, tags);

      return 0.7 * genreAffinity + 0.3 * tagOverlap; // 0..1
    }

    double quality(Map<String, dynamic> g) {
      final likes = _getInt(g, ['likesCount', 'Likes', 'LikesCount']);
      final comp = _getDouble(g, ['completionRate', 'CompletionRate']);
      final watch = _getDouble(g, [
        'avgWatchSec',
        'watchSecAvg',
        'AvgWatchSec',
      ]);
      return 0.5 * _norm(likes.toDouble(), stats.likesMin, stats.likesMax) +
          0.3 * _norm(comp, stats.compMin, stats.compMax) +
          0.2 * _norm(watch, stats.watchMin, stats.watchMax);
    }

    double fresh(Map<String, dynamic> g) {
      final created = _getDate(g, ['createdAt', 'CreatedAt']);
      if (created == null) return 0.0;
      final days = DateTime.now().difference(created).inDays.toDouble();
      const tau = 14.0; // ~two weeks half-life vibe
      return math.exp(-days / tau); // 1 today, decays with time
    }

    double diversityPenalty(Map<String, dynamic> g) {
      final tags = _stringList(g['tags'] ?? g['Tags']);
      if (tags.isEmpty || _recentTags.isEmpty) return 0.0;
      return _cosineFromSets(
        tags,
        _recentTags,
      ); // 0..1 similar -> higher penalty
    }

    double sameAuthorPenalty(Map<String, dynamic> g) {
      final authorId = (g['authorId'] ?? g['AuthorId'] ?? '').toString();
      if (authorId.isEmpty) return 0.0;
      return _recentAuthors.contains(authorId) ? 1.0 : 0.0;
    }

    double score(Map<String, dynamic> g) {
      final sInterest = interest(g);
      final sQuality = quality(g);
      final sFresh = fresh(g);
      return 0.40 * sInterest +
          0.35 * sQuality +
          0.20 * sFresh -
          0.10 * diversityPenalty(g) -
          0.05 * sameAuthorPenalty(g);
    }

    final ranked =
        pool
            .where((g) {
              final id = (g['id'] ?? g['Id'] ?? g['gameId'] ?? '').toString();
              return id.isEmpty ? true : !_blocked.contains(id);
            })
            .map((g) => MapEntry(g, score(g)))
            .toList()
          ..sort((a, b) => b.value.compareTo(a.value));

    // Diversity pass (MMR-lite) using tag similarity between items
    final diversified = _mmr(
      ranked.map((e) => e.key).toList(),
      (g) => score(g),
      (a, b) => _jaccard(
        _stringList(a['tags'] ?? a['Tags']),
        _stringList(b['tags'] ?? b['Tags']),
      ),
      lambda: lambda,
      k: math.min(50, ranked.length),
    );

    // ε-greedy (sprinkle exploration)
    final explored = _epsilonGreedy(diversified, epsilon: epsilon);
    return explored;
  }
}

// ---------- Helpers ----------

class _Stats {
  final double likesMin, likesMax, compMin, compMax, watchMin, watchMax;
  _Stats({
    required this.likesMin,
    required this.likesMax,
    required this.compMin,
    required this.compMax,
    required this.watchMin,
    required this.watchMax,
  });

  factory _Stats.from(List<Map<String, dynamic>> games) {
    double lMin = double.infinity, lMax = -double.infinity;
    double cMin = double.infinity, cMax = -double.infinity;
    double wMin = double.infinity, wMax = -double.infinity;

    for (final g in games) {
      final likes = _getInt(g, [
        'likesCount',
        'Likes',
        'LikesCount',
      ]).toDouble();
      final comp = _getDouble(g, ['completionRate', 'CompletionRate']);
      final watch = _getDouble(g, [
        'avgWatchSec',
        'watchSecAvg',
        'AvgWatchSec',
      ]);
      lMin = math.min(lMin, likes);
      lMax = math.max(lMax, likes);
      cMin = math.min(cMin, comp);
      cMax = math.max(cMax, comp);
      wMin = math.min(wMin, watch);
      wMax = math.max(wMax, watch);
    }

    if (!lMin.isFinite) lMin = 0;
    if (!lMax.isFinite) lMax = 1;
    if (!cMin.isFinite) cMin = 0;
    if (!cMax.isFinite) cMax = 1;
    if (!wMin.isFinite) wMin = 0;
    if (!wMax.isFinite) wMax = 1;

    // avoid zero ranges
    if (lMax == lMin) lMax = lMin + 1;
    if (cMax == cMin) cMax = cMin + 1;
    if (wMax == wMin) wMax = wMin + 1;

    return _Stats(
      likesMin: lMin,
      likesMax: lMax,
      compMin: cMin,
      compMax: cMax,
      watchMin: wMin,
      watchMax: wMax,
    );
  }
}

List<Map<String, dynamic>> _dedupeById(List<Map<String, dynamic>> list) {
  final seen = <String>{};
  final out = <Map<String, dynamic>>[];
  for (final g in list) {
    final id = (g['id'] ?? g['Id'] ?? g['gameId'] ?? '').toString();
    final key = id.isEmpty ? g.hashCode.toString() : id;
    if (seen.add(key)) out.add(g);
  }
  return out;
}

List<String> _stringList(dynamic v) {
  if (v is List) {
    return v
        .map((e) => e?.toString() ?? '')
        .where((s) => s.isNotEmpty)
        .toList();
  }
  return const <String>[];
}

int _getInt(Map<String, dynamic> g, List<String> keys) {
  for (final k in keys) {
    final v = g[k];
    if (v is int) return v;
    if (v is double) return v.round();
    if (v is String) {
      final p = int.tryParse(v);
      if (p != null) return p;
    }
  }
  return 0;
}

double _getDouble(Map<String, dynamic> g, List<String> keys) {
  for (final k in keys) {
    final v = g[k];
    if (v is double) return v;
    if (v is int) return v.toDouble();
    if (v is String) {
      final p = double.tryParse(v);
      if (p != null) return p;
    }
  }
  return 0.0;
}

DateTime? _getDate(Map<String, dynamic> g, List<String> keys) {
  for (final k in keys) {
    final v = g[k];
    if (v is DateTime) return v;
    if (v is String) {
      final p = DateTime.tryParse(v);
      if (p != null) return p;
    }
  }
  return null;
}

double _norm(double x, double min, double max) {
  final d = max - min;
  if (d <= 0) return 0;
  return ((x - min) / d).clamp(0.0, 1.0);
}

/// Overlap of two tag lists (0..1)
double _overlap(List<String> a, List<String> b) {
  if (a.isEmpty || b.isEmpty) return 0.0;
  final sa = a.toSet();
  final sb = b.toSet();
  final inter = sa.intersection(sb).length.toDouble();
  return inter / math.sqrt(sa.length * sb.length);
}

/// Cosine similarity using bag-of-words from set union (0..1)
double _cosineFromSets(List<String> a, List<String> b) {
  if (a.isEmpty || b.isEmpty) return 0.0;
  final vocab = <String>{}
    ..addAll(a)
    ..addAll(b);
  final va = <double>[];
  final vb = <double>[];
  for (final t in vocab) {
    va.add(a.contains(t) ? 1.0 : 0.0);
    vb.add(b.contains(t) ? 1.0 : 0.0);
  }
  double dot = 0, na = 0, nb = 0;
  for (var i = 0; i < va.length; i++) {
    dot += va[i] * vb[i];
    na += va[i] * va[i];
    nb += vb[i] * vb[i];
  }
  if (na == 0 || nb == 0) return 0.0;
  return dot / (math.sqrt(na) * math.sqrt(nb));
}

/// Jaccard similarity between two tag lists (0..1)
double _jaccard(List<String> a, List<String> b) {
  if (a.isEmpty || b.isEmpty) return 0.0;
  final sa = a.toSet();
  final sb = b.toSet();
  final inter = sa.intersection(sb).length.toDouble();
  final uni = sa.union(sb).length.toDouble();
  if (uni == 0) return 0.0;
  return inter / uni;
}

/// Maximal Marginal Relevance selection
List<Map<String, dynamic>> _mmr(
  List<Map<String, dynamic>> items,
  double Function(Map<String, dynamic>) scoreFn,
  double Function(Map<String, dynamic>, Map<String, dynamic>) simFn, {
  required double lambda,
  int? k,
}) {
  final selected = <Map<String, dynamic>>[];
  final remaining = List<Map<String, dynamic>>.from(items);
  final pick = k ?? items.length;

  while (selected.length < pick && remaining.isNotEmpty) {
    Map<String, dynamic>? best;
    double bestVal = -1e9;

    for (final g in remaining) {
      final relevance = scoreFn(g);
      double redundancy = 0.0;
      for (final s in selected) {
        redundancy = math.max(redundancy, simFn(g, s));
      }
      final mmr = lambda * relevance - (1 - lambda) * redundancy;
      if (mmr > bestVal) {
        bestVal = mmr;
        best = g;
      }
    }

    if (best != null) {
      selected.add(best);
      remaining.remove(best);
    } else {
      break;
    }
  }

  return selected;
}

/// ε-greedy reordering: shuffle a small portion near the front
List<Map<String, dynamic>> _epsilonGreedy(
  List<Map<String, dynamic>> ranked, {
  double epsilon = 0.10,
}) {
  if (ranked.length <= 2 || epsilon <= 0) return ranked;
  final rng = math.Random();
  final out = List<Map<String, dynamic>>.from(ranked);

  // number of exploration swaps ~ epsilon * N
  final swaps = (epsilon * ranked.length).round();
  for (var i = 0; i < swaps; i++) {
    final a = rng.nextInt(out.length);
    final b = rng.nextInt(out.length);
    final tmp = out[a];
    out[a] = out[b];
    out[b] = tmp;
  }
  return out;
}
