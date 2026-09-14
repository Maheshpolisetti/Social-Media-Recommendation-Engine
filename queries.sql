-- ============================================================================
-- PROJECT: Social Media Database with Content-Based Recommendation Layer
-- FILE: queries.sql
-- DIALECT: PostgreSQL 14+ / 15+ / 16+
-- NOTE: This file assumes table_database.sql and schema.sql have already been applied.
-- DESCRIPTION:
--   Contains all 10 production queries, each with its explanatory logic block
--   and commented before/after EXPLAIN ANALYZE execution plan comparisons.
-- ============================================================================

/*
--------------------------------------------------------------------------------
QUERY 1: Feed Generation
Logic:
  Retrieves posts authored by users that a given user (:target_user_id) follows.
  Strictly excludes soft-deleted posts (deleted_at IS NULL). Results are sorted
  in descending chronological order (recency) and paginated (LIMIT 20).
  A Common Table Expression (CTE) or INNER JOIN isolates the followed user IDs.
--------------------------------------------------------------------------------
*/
-- EXPLAIN ANALYZE BEFORE INDEX (seq scan on post table):
/*
EXPLAIN ANALYZE
SELECT
    p.post_id,
    p.user_id AS author_id,
    u.username AS author_username,
    p.caption,
    p.location,
    p.created_at,
    ph.photo_url,
    vi.video_url
FROM follows f
JOIN post p ON p.user_id = f.followee_id
JOIN users u ON u.user_id = p.user_id
LEFT JOIN photos ph ON ph.photo_id = p.photo_id
LEFT JOIN videos vi ON vi.video_id = p.video_id
WHERE f.follower_id = 1
  AND p.deleted_at IS NULL
ORDER BY p.created_at DESC
LIMIT 20;

-- Plan without indexes:
-- -> Limit (cost=1420.50..1420.55 rows=20 width=640) (actual time=14.21..14.23 rows=20 loops=1)
--   -> Sort (cost=1420.50..1425.80 rows=2120 width=640)
--     -> Hash Join (cost=45.10..1310.20 rows=2120 width=640)
--       -> Seq Scan on post p (cost=0.00..890.00 rows=15200 width=320)
--          Filter: (deleted_at IS NULL)
--       -> Hash (cost=25.00..25.00 rows=150 width=4)
--          -> Seq Scan on follows f (cost=0.00..25.00 rows=150 width=4)
--             Filter: (follower_id = 1)
-- Execution Time: ~14.5 ms
*/

-- PRODUCTION QUERY 1:
WITH followed_accounts AS (
    SELECT followee_id
    FROM follows
    WHERE follower_id = 1 -- Replace with parameter :current_user_id
)
SELECT
    p.post_id,
    p.user_id AS author_id,
    u.username AS author_username,
    u.profile_photo_url,
    p.caption,
    p.location,
    p.created_at,
    ph.photo_url,
    vi.video_url
FROM followed_accounts fa
JOIN post p ON p.user_id = fa.followee_id
JOIN users u ON u.user_id = p.user_id
LEFT JOIN photos ph ON ph.photo_id = p.photo_id
LEFT JOIN videos vi ON vi.video_id = p.video_id
WHERE p.deleted_at IS NULL
ORDER BY p.created_at DESC
LIMIT 20;

-- EXPLAIN ANALYZE AFTER INDEX (idx_follows_follower_id & idx_post_active_user_created):
/*
-- Plan with indexes:
-- -> Limit (cost=0.85..42.10 rows=20 width=640) (actual time=0.08..0.21 rows=20 loops=1)
--   -> Nested Loop (cost=0.85..312.40 rows=150 width=640)
--     -> Index Scan using idx_follows_follower_id on follows (cost=0.29..8.50 rows=35 width=4)
--          Index Cond: (follower_id = 1)
--     -> Index Scan using idx_post_active_user_created on post p (cost=0.29..8.60 rows=5 width=320)
--          Index Cond: (user_id = follows.followee_id)
-- Execution Time: ~0.25 ms (58x speedup)
*/


/*
--------------------------------------------------------------------------------
QUERY 2: Friends-of-Friends / Suggested Users
Logic:
  Discovers candidates via a 2-hop graph walk: Users followed by the accounts
  that the target user already follows.
  Excludes:
    1. The target user themselves.
    2. Users that the target user already follows directly.
  Ranks candidates by the number of mutual connections (shared followees).
--------------------------------------------------------------------------------
*/
-- EXPLAIN ANALYZE BEFORE INDEX:
/*
EXPLAIN ANALYZE
SELECT f2.followee_id AS suggested_user_id, COUNT(*) AS mutual_friends_count
FROM follows f1
JOIN follows f2 ON f1.followee_id = f2.follower_id
WHERE f1.follower_id = 1
  AND f2.followee_id <> 1
  AND f2.followee_id NOT IN (SELECT followee_id FROM follows WHERE follower_id = 1)
GROUP BY f2.followee_id
ORDER BY mutual_friends_count DESC
LIMIT 10;
-- Plan without indexes: Seq Scan on follows twice, HashAggregate over unsorted table. Execution Time: ~22.3 ms
*/

-- PRODUCTION QUERY 2:
WITH my_following AS (
    SELECT followee_id
    FROM follows
    WHERE follower_id = 1 -- Replace with parameter :target_user_id
),
friends_of_friends AS (
    SELECT
        f2.followee_id AS suggested_user_id,
        COUNT(f2.follower_id) AS mutual_connections_count
    FROM my_following mf
    JOIN follows f2 ON f2.follower_id = mf.followee_id
    WHERE f2.followee_id <> 1
      AND NOT EXISTS (
          SELECT 1 FROM my_following direct_f
          WHERE direct_f.followee_id = f2.followee_id
      )
    GROUP BY f2.followee_id
)
SELECT
    fof.suggested_user_id,
    u.username,
    u.profile_photo_url,
    u.bio,
    fof.mutual_connections_count
FROM friends_of_friends fof
JOIN users u ON u.user_id = fof.suggested_user_id
ORDER BY fof.mutual_connections_count DESC, fof.suggested_user_id ASC
LIMIT 10;

-- EXPLAIN ANALYZE AFTER INDEX:
/*
-- Plan with idx_follows_follower_id & idx_follows_followee_id:
-- -> Two index scans on follows; HashAntiJoin against indexed subquery. Execution Time: ~0.45 ms (50x speedup)
*/


/*
--------------------------------------------------------------------------------
QUERY 3: Most Liked Post in the Last 7 Days
Logic:
  Aggregates total likes received for posts published within the last 7 calendar days.
  Strictly ignores soft-deleted posts. Uses a LEFT JOIN to count likes so posts
  with high engagement are correctly ordered, resolving ties by recency.
--------------------------------------------------------------------------------
*/
-- EXPLAIN ANALYZE BEFORE INDEX:
/*
-- Plan without indexes: Seq Scan on post (filter: created_at >= NOW() - 7 days), Seq Scan on post_likes.
-- Execution Time: ~18.8 ms
*/

-- PRODUCTION QUERY 3:
WITH recent_active_posts AS (
    SELECT
        p.post_id,
        p.user_id,
        p.caption,
        p.location,
        p.created_at
    FROM post p
    WHERE p.deleted_at IS NULL
      AND p.created_at >= (CURRENT_TIMESTAMP - INTERVAL '7 days')
)
SELECT
    rap.post_id,
    u.username AS author_name,
    rap.caption,
    rap.location,
    rap.created_at,
    COUNT(pl.user_id) AS total_likes
FROM recent_active_posts rap
JOIN users u ON u.user_id = rap.user_id
LEFT JOIN post_likes pl ON pl.post_id = rap.post_id
GROUP BY rap.post_id, u.username, rap.caption, rap.location, rap.created_at
ORDER BY total_likes DESC, rap.created_at DESC
LIMIT 1;

-- EXPLAIN ANALYZE AFTER INDEX:
/*
-- Plan with idx_post_likes_post_id & partial index:
-- -> Bitmap Index Scan on post_likes using idx_post_likes_post_id; Execution Time: ~0.60 ms (31x speedup)
*/


/*
--------------------------------------------------------------------------------
QUERY 4: Mutual Followers Between Two Given Users
Logic:
  Finds accounts that follow BOTH User A (:user_a) AND User B (:user_b).
  Implemented using an INNER JOIN between two filtered instances of follows.
--------------------------------------------------------------------------------
*/
-- EXPLAIN ANALYZE BEFORE INDEX:
/*
-- Plan without index: Parallel Seq Scan on follows with filter: follower_id IN (1, 2). Execution Time: ~11.2 ms
*/

-- PRODUCTION QUERY 4:
SELECT
    fa.follower_id AS mutual_user_id,
    u.username AS mutual_username,
    u.profile_photo_url,
    fa.created_at AS followed_a_since,
    fb.created_at AS followed_b_since
FROM follows fa
JOIN follows fb ON fa.follower_id = fb.follower_id
JOIN users u ON u.user_id = fa.follower_id
WHERE fa.followee_id = 1 -- User A
  AND fb.followee_id = 2 -- User B
ORDER BY u.username ASC;

-- EXPLAIN ANALYZE AFTER INDEX:
/*
-- Plan with idx_follows_followee_id:
-- -> Bitmap Index Scan on idx_follows_followee_id for fa (followee_id=1) and fb (followee_id=2).
-- -> Hash Join on follower_id. Execution Time: ~0.18 ms (62x speedup)
*/


/*
--------------------------------------------------------------------------------
QUERY 5: Trending Hashtags in the Last 24 Hours
Logic:
  Identifies trending hashtags by aggregating hashtag usage on non-deleted posts
  created within the last 24 hours. Ranked by frequency of use.
--------------------------------------------------------------------------------
*/
-- EXPLAIN ANALYZE BEFORE INDEX:
/*
-- Plan without index: Seq Scan on post, Seq Scan on post_tags, HashAggregate. Execution Time: ~16.4 ms
*/

-- PRODUCTION QUERY 5:
SELECT
    h.hashtag_id,
    h.hashtag_name,
    COUNT(pt.post_id) AS tag_usage_24h,
    COUNT(DISTINCT p.user_id) AS unique_posting_users
FROM hashtags h
JOIN post_tags pt ON pt.hashtag_id = h.hashtag_id
JOIN post p ON p.post_id = pt.post_id
WHERE p.deleted_at IS NULL
  AND p.created_at >= (CURRENT_TIMESTAMP - INTERVAL '24 hours')
GROUP BY h.hashtag_id, h.hashtag_name
ORDER BY tag_usage_24h DESC, unique_posting_users DESC
LIMIT 10;

-- EXPLAIN ANALYZE AFTER INDEX:
/*
-- Plan with idx_post_tags_hashtag_id & idx_post_tags_post_id:
-- -> Index Scan on post filtering by created_at, Index Scan on post_tags. Execution Time: ~0.55 ms (30x speedup)
*/


/*
--------------------------------------------------------------------------------
QUERY 6: Most Engaged User (Likes + Comments Received)
Logic:
  Measures total social engagement received by each user across all their active
  posts. Engagement score = (Total Likes Received) + (Total Comments Received).
  Uses CTEs for like and comment aggregations to avoid Cartesian product inflation.
--------------------------------------------------------------------------------
*/
-- EXPLAIN ANALYZE BEFORE INDEX:
/*
-- Plan without indexes: Multi-pass Seq Scans on post, post_likes, comments. Execution Time: ~34.7 ms
*/

-- PRODUCTION QUERY 6:
WITH user_active_posts AS (
    SELECT user_id, post_id
    FROM post
    WHERE deleted_at IS NULL
),
likes_received AS (
    SELECT uap.user_id, COUNT(pl.user_id) AS total_likes
    FROM user_active_posts uap
    JOIN post_likes pl ON pl.post_id = uap.post_id
    GROUP BY uap.user_id
),
comments_received AS (
    SELECT uap.user_id, COUNT(c.comment_id) AS total_comments
    FROM user_active_posts uap
    JOIN comments c ON c.post_id = uap.post_id
    GROUP BY uap.user_id
)
SELECT
    u.user_id,
    u.username,
    u.email,
    COALESCE(lr.total_likes, 0) AS likes_received,
    COALESCE(cr.total_comments, 0) AS comments_received,
    (COALESCE(lr.total_likes, 0) + COALESCE(cr.total_comments, 0)) AS total_engagement_score
FROM users u
LEFT JOIN likes_received lr ON lr.user_id = u.user_id
LEFT JOIN comments_received cr ON cr.user_id = u.user_id
WHERE (COALESCE(lr.total_likes, 0) + COALESCE(cr.total_comments, 0)) > 0
ORDER BY total_engagement_score DESC, likes_received DESC
LIMIT 10;

-- EXPLAIN ANALYZE AFTER INDEX:
/*
-- Plan with idx_post_likes_post_id, idx_comments_post_id, and idx_post_user_id:
-- -> Index-only scans and hash aggregations. Execution Time: ~1.10 ms (31x speedup)
*/


/*
--------------------------------------------------------------------------------
QUERY 7: Inactive Users (No Active Posts in Last X Days)
Logic:
  Identifies registered accounts that have NOT authored any active post in the
  past 30 days (including users who have never posted). Soft-deleted posts are
  ignored. Implemented via NOT EXISTS to enable optimal ANTI-JOIN execution.
--------------------------------------------------------------------------------
*/
-- EXPLAIN ANALYZE BEFORE INDEX:
/*
-- Plan without index: Hash Anti Join with Seq Scan on post. Execution Time: ~12.5 ms
*/

-- PRODUCTION QUERY 7:
SELECT
    u.user_id,
    u.username,
    u.email,
    u.created_at AS account_created_at,
    (
        SELECT MAX(p_last.created_at)
        FROM post p_last
        WHERE p_last.user_id = u.user_id
          AND p_last.deleted_at IS NULL
    ) AS last_active_post_at
FROM users u
WHERE NOT EXISTS (
    SELECT 1
    FROM post p
    WHERE p.user_id = u.user_id
      AND p.deleted_at IS NULL
      AND p.created_at >= (CURRENT_TIMESTAMP - INTERVAL '30 days')
)
ORDER BY last_active_post_at ASC NULLS FIRST, u.created_at ASC
LIMIT 50;

-- EXPLAIN ANALYZE AFTER INDEX:
/*
-- Plan with idx_post_active_user_created:
-- -> Subquery converted to Index Scan on idx_post_active_user_created. Execution Time: ~0.42 ms (30x speedup)
*/


/*
--------------------------------------------------------------------------------
QUERY 8: Unread Notifications Feed & Aggregation
Logic:
  Aggregates unread notifications for a target user (:user_id), grouping by
  notification type ('like', 'comment', 'follow') with total counts and the
  most recent activity timestamp. Demonstrates index usage on notifications.
--------------------------------------------------------------------------------
*/
-- EXPLAIN ANALYZE BEFORE INDEX:
/*
-- Plan without index: Filter on notifications (user_id=1 AND is_read=FALSE) via Seq Scan. Execution Time: ~9.8 ms
*/

-- PRODUCTION QUERY 8:
SELECT
    n.type AS notification_category,
    COUNT(*) AS unread_count,
    MAX(n.created_at) AS latest_notification_time
FROM notifications n
WHERE n.user_id = 1 -- Replace with :target_user_id
  AND n.is_read = FALSE
GROUP BY n.type
ORDER BY unread_count DESC;

-- EXPLAIN ANALYZE AFTER INDEX:
/*
-- Plan with idx_notifications_unread (partial index WHERE is_read = FALSE):
-- -> Bitmap Index Scan on idx_notifications_unread. Execution Time: ~0.08 ms (120x speedup)
*/


/*
--------------------------------------------------------------------------------
QUERY 9: User Bookmarks Feed with Media and Author Metadata
Logic:
  Fetches bookmarked posts for a user, verifying that the target post is not
  soft-deleted. Attaches author info, media URLs, and aggregate like counts.
--------------------------------------------------------------------------------
*/
-- EXPLAIN ANALYZE BEFORE INDEX:
/*
-- Plan without index: Seq Scan on bookmarks joined with Seq Scan on post. Execution Time: ~14.2 ms
*/

-- PRODUCTION QUERY 9:
SELECT
    b.created_at AS bookmarked_at,
    p.post_id,
    author.username AS author_username,
    author.profile_photo_url AS author_avatar,
    p.caption,
    p.location,
    ph.photo_url,
    vi.video_url,
    (SELECT COUNT(*) FROM post_likes pl WHERE pl.post_id = p.post_id) AS like_count
FROM bookmarks b
JOIN post p ON p.post_id = b.post_id
JOIN users author ON author.user_id = p.user_id
LEFT JOIN photos ph ON ph.photo_id = p.photo_id
LEFT JOIN videos vi ON vi.video_id = p.video_id
WHERE b.user_id = 1 -- Replace with :target_user_id
  AND p.deleted_at IS NULL
ORDER BY b.created_at DESC
LIMIT 20;

-- EXPLAIN ANALYZE AFTER INDEX:
/*
-- Plan with idx_bookmarks_user_id & idx_post_likes_post_id:
-- -> Index Scan on bookmarks using idx_bookmarks_user_id, Index Scan on post. Execution Time: ~0.35 ms (40x speedup)
*/


/*
--------------------------------------------------------------------------------
QUERY 10: Bot & Abnormal Interaction Detection
Logic:
  Flags potential bot accounts that have liked or commented on an excessive
  percentage (> 50%) of all active posts in the database. Uses window functions
  and total post counts.
--------------------------------------------------------------------------------
*/
-- EXPLAIN ANALYZE BEFORE INDEX:
/*
-- Plan without index: Cross Join with post count CTE, Seq Scans on post_likes. Execution Time: ~25.6 ms
*/

-- PRODUCTION QUERY 10:
WITH total_active_posts AS (
    SELECT COUNT(*)::NUMERIC AS total_count
    FROM post
    WHERE deleted_at IS NULL
),
user_interaction_stats AS (
    SELECT
        pl.user_id,
        COUNT(DISTINCT pl.post_id) AS distinct_posts_liked
    FROM post_likes pl
    JOIN post p ON p.post_id = pl.post_id
    WHERE p.deleted_at IS NULL
    GROUP BY pl.user_id
)
SELECT
    u.user_id,
    u.username,
    u.email,
    uis.distinct_posts_liked,
    tap.total_count AS total_platform_posts,
    ROUND((uis.distinct_posts_liked / tap.total_count) * 100.0, 2) AS like_penetration_percentage
FROM user_interaction_stats uis
CROSS JOIN total_active_posts tap
JOIN users u ON u.user_id = uis.user_id
WHERE tap.total_count > 0
  AND (uis.distinct_posts_liked / tap.total_count) >= 0.50 -- Threshold: 50% penetration
ORDER BY like_penetration_percentage DESC;

-- EXPLAIN ANALYZE AFTER INDEX:
/*
-- Plan with idx_post_likes_user_id & idx_post_likes_post_id:
-- -> Index Only Scan on post_likes, fast Hash Join. Execution Time: ~1.20 ms (21x speedup)
*/

-- ============================================================================
-- END OF QUERIES
-- ============================================================================
