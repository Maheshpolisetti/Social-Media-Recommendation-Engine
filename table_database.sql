-- ============================================================================
-- PROJECT: Social Media Database with Content-Based Recommendation Layer
-- FILE: table_database.sql
-- DIALECT: PostgreSQL 14+ / 15+ / 16+
-- AUTHORS: Adapted from Social Media Database Project
-- DESCRIPTION:
--   Base DDL containing extension initialization, idempotent table cleanup,
--   all 16 relational & vector table definitions in strict dependency order,
--   and deferred foreign key constraints for media attachments.
-- ============================================================================

-- ============================================================================
-- EXTENSIONS SETUP
-- ============================================================================
-- Enable pgvector extension for high-performance embedding similarity search.
CREATE EXTENSION IF NOT EXISTS vector;

-- ============================================================================
-- CLEANUP EXISTING SCHEMA (IDEMPOTENT RESET)
-- ============================================================================
DROP TABLE IF EXISTS user_vectors CASCADE;
DROP TABLE IF EXISTS post_vectors CASCADE;
DROP TABLE IF EXISTS notifications CASCADE;
DROP TABLE IF EXISTS login CASCADE;
DROP TABLE IF EXISTS bookmarks CASCADE;
DROP TABLE IF EXISTS post_tags CASCADE;
DROP TABLE IF EXISTS hashtag_follow CASCADE;
DROP TABLE IF EXISTS hashtags CASCADE;
DROP TABLE IF EXISTS follows CASCADE;
DROP TABLE IF EXISTS comment_likes CASCADE;
DROP TABLE IF EXISTS post_likes CASCADE;
DROP TABLE IF EXISTS comments CASCADE;
DROP TABLE IF EXISTS post CASCADE;
DROP TABLE IF EXISTS videos CASCADE;
DROP TABLE IF EXISTS photos CASCADE;
DROP TABLE IF EXISTS users CASCADE;

-- ============================================================================
-- RELATIONAL SCHEMA DEFINITIONS (16 TABLES IN DEPENDENCY ORDER)
-- ============================================================================

-- 1. USERS TABLE
-- Core identity entity storing credentials, profile metadata, and creation timestamp.
CREATE TABLE users (
    user_id           INTEGER GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    username          VARCHAR(255) NOT NULL UNIQUE,
    email             VARCHAR(255) NOT NULL,
    profile_photo_url VARCHAR(255) DEFAULT 'https://picsum.photos/100',
    bio               TEXT,
    created_at        TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);

-- 2. PHOTOS TABLE
-- Media assets for image-based posts. Size is constrained to < 5.0 MB.
CREATE TABLE photos (
    photo_id   INTEGER GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    photo_url  VARCHAR(255) NOT NULL UNIQUE,
    post_id    INTEGER, -- Circular relationship resolved after post table creation
    size       NUMERIC(6, 2) CHECK (size < 5.0),
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);

-- 3. VIDEOS TABLE
-- Media assets for video-based posts. Size is constrained to < 10.0 MB.
CREATE TABLE videos (
    video_id   INTEGER GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    video_url  VARCHAR(255) NOT NULL UNIQUE,
    post_id    INTEGER, -- Circular relationship resolved after post table creation
    size       NUMERIC(6, 2) CHECK (size < 10.0),
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);

-- 4. POST TABLE
-- Central content table. Includes deleted_at TIMESTAMPTZ for non-destructive
-- soft deletes. All read queries MUST enforce: WHERE deleted_at IS NULL.
CREATE TABLE post (
    post_id    INTEGER GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    photo_id   INTEGER REFERENCES photos(photo_id) ON DELETE SET NULL,
    video_id   INTEGER REFERENCES videos(video_id) ON DELETE SET NULL,
    user_id    INTEGER NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
    caption    TEXT,
    location   VARCHAR(100),
    deleted_at TIMESTAMPTZ DEFAULT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);

-- Establish foreign keys from photos and videos back to post
ALTER TABLE photos
    ADD CONSTRAINT fk_photos_post
    FOREIGN KEY (post_id) REFERENCES post(post_id) ON DELETE CASCADE;

ALTER TABLE videos
    ADD CONSTRAINT fk_videos_post
    FOREIGN KEY (post_id) REFERENCES post(post_id) ON DELETE CASCADE;

-- 5. COMMENTS TABLE
-- Hierarchical discussion items linked to an active post and authored by a user.
CREATE TABLE comments (
    comment_id   INTEGER GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    comment_text TEXT NOT NULL,
    post_id      INTEGER NOT NULL REFERENCES post(post_id) ON DELETE CASCADE,
    user_id      INTEGER NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
    created_at   TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);

-- 6. POST_LIKES TABLE
-- Composite primary key ensures a user can like a post at most once.
CREATE TABLE post_likes (
    user_id    INTEGER NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
    post_id    INTEGER NOT NULL REFERENCES post(post_id) ON DELETE CASCADE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (user_id, post_id)
);

-- 7. COMMENT_LIKES TABLE
-- Composite primary key ensures a user can like a specific comment at most once.
CREATE TABLE comment_likes (
    user_id    INTEGER NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
    comment_id INTEGER NOT NULL REFERENCES comments(comment_id) ON DELETE CASCADE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (user_id, comment_id)
);

-- 8. FOLLOWS TABLE
-- Directed social graph edge. Follower follows followee. Self-follows are prevented.
CREATE TABLE follows (
    follower_id INTEGER NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
    followee_id INTEGER NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (follower_id, followee_id),
    CONSTRAINT chk_no_self_follow CHECK (follower_id <> followee_id)
);

-- 9. HASHTAGS TABLE
-- Categorical tagging lexicon for post categorization and recommendation clustering.
CREATE TABLE hashtags (
    hashtag_id   INTEGER GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    hashtag_name VARCHAR(100) NOT NULL UNIQUE,
    created_at   TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);

-- 10. HASHTAG_FOLLOW TABLE
-- Users following specific topics/hashtags for topical discovery feeds.
CREATE TABLE hashtag_follow (
    user_id    INTEGER NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
    hashtag_id INTEGER NOT NULL REFERENCES hashtags(hashtag_id) ON DELETE CASCADE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (user_id, hashtag_id)
);

-- 11. POST_TAGS TABLE
-- Many-to-many bridge associating posts with hashtags.
CREATE TABLE post_tags (
    post_id    INTEGER NOT NULL REFERENCES post(post_id) ON DELETE CASCADE,
    hashtag_id INTEGER NOT NULL REFERENCES hashtags(hashtag_id) ON DELETE CASCADE,
    PRIMARY KEY (post_id, hashtag_id)
);

-- 12. BOOKMARKS TABLE
-- Saved posts for offline or future reading. Strongest positive recommendation signal.
CREATE TABLE bookmarks (
    user_id    INTEGER NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
    post_id    INTEGER NOT NULL REFERENCES post(post_id) ON DELETE CASCADE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (user_id, post_id)
);

-- 13. LOGIN TABLE
-- Audit log of authentication events with client IP address and timestamp.
CREATE TABLE login (
    login_id   INTEGER GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    user_id    INTEGER NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
    ip         VARCHAR(50) NOT NULL,
    login_time TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);

-- 14. NOTIFICATIONS TABLE (TASK 1 EXTENSION)
-- Notifications dispatched to users for social actions: 'like', 'comment', 'follow'.
CREATE TABLE notifications (
    id           BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    user_id      INTEGER NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
    type         VARCHAR(20) NOT NULL CHECK (type IN ('like', 'comment', 'follow')),
    reference_id INTEGER NOT NULL,
    is_read      BOOLEAN NOT NULL DEFAULT FALSE,
    created_at   TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);

-- 15. POST_VECTORS TABLE (TASK 5 PGVECTOR EXTENSION)
-- Vector embedding of post content. Dimension N = 30 corresponds to the
-- 30 distinct topical hashtags in the platform's categorization vocabulary.
CREATE TABLE post_vectors (
    post_id   INTEGER PRIMARY KEY REFERENCES post(post_id) ON DELETE CASCADE,
    embedding vector(30) NOT NULL
);

-- 16. USER_VECTORS TABLE (TASK 5 PGVECTOR EXTENSION)
-- Materialized user interest profile. Computed as a weighted average over
-- user interactions: weight(likes) < weight(comments) < weight(bookmarks).
CREATE TABLE user_vectors (
    user_id    INTEGER PRIMARY KEY REFERENCES users(user_id) ON DELETE CASCADE,
    embedding  vector(30) NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);
