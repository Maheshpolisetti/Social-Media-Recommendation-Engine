-- ============================================================================
-- PROJECT: Social Media Database with Content-Based Recommendation Layer
-- FILE: schema.sql
-- DIALECT: PostgreSQL 14+ / 15+ / 16+
-- AUTHORS: Adapted from Social Media Database Project
-- PREREQUISITE:
--   Assumes table_database.sql has already been executed to create all 16 tables.
-- DESCRIPTION:
--   Contains all PL/pgSQL trigger functions, event-driven notification triggers,
--   and comprehensive indexing strategies (foreign key B-Trees, supporting indexes,
--   partial indexes for active posts, and the HNSW vector index).
-- ============================================================================

-- ============================================================================
-- EVENT-DRIVEN NOTIFICATION TRIGGERS
-- ============================================================================

-- Trigger 1: AFTER INSERT ON post_likes -> Notify post owner (skip if self-like)
CREATE OR REPLACE FUNCTION fn_notify_post_like()
RETURNS TRIGGER AS $$
DECLARE
    v_post_owner_id INTEGER;
BEGIN
    SELECT user_id INTO v_post_owner_id
    FROM post
    WHERE post_id = NEW.post_id;

    -- Avoid notifying if post owner liked their own post
    IF v_post_owner_id IS NOT NULL AND NEW.user_id <> v_post_owner_id THEN
        INSERT INTO notifications (user_id, type, reference_id, is_read, created_at)
        VALUES (v_post_owner_id, 'like', NEW.post_id, FALSE, CURRENT_TIMESTAMP);
    END IF;

    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

CREATE OR REPLACE TRIGGER trg_after_insert_post_likes
AFTER INSERT ON post_likes
FOR EACH ROW
EXECUTE FUNCTION fn_notify_post_like();


-- Trigger 2: AFTER INSERT ON comments -> Notify post owner (skip if self-comment)
CREATE OR REPLACE FUNCTION fn_notify_comment()
RETURNS TRIGGER AS $$
DECLARE
    v_post_owner_id INTEGER;
BEGIN
    SELECT user_id INTO v_post_owner_id
    FROM post
    WHERE post_id = NEW.post_id;

    -- Avoid notifying if post owner commented on their own post
    IF v_post_owner_id IS NOT NULL AND NEW.user_id <> v_post_owner_id THEN
        INSERT INTO notifications (user_id, type, reference_id, is_read, created_at)
        VALUES (v_post_owner_id, 'comment', NEW.comment_id, FALSE, CURRENT_TIMESTAMP);
    END IF;

    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

CREATE OR REPLACE TRIGGER trg_after_insert_comments
AFTER INSERT ON comments
FOR EACH ROW
EXECUTE FUNCTION fn_notify_comment();


-- Trigger 3: AFTER INSERT ON follows -> Notify the followed user
CREATE OR REPLACE FUNCTION fn_notify_follow()
RETURNS TRIGGER AS $$
BEGIN
    INSERT INTO notifications (user_id, type, reference_id, is_read, created_at)
    VALUES (NEW.followee_id, 'follow', NEW.follower_id, FALSE, CURRENT_TIMESTAMP);

    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

CREATE OR REPLACE TRIGGER trg_after_insert_follows
AFTER INSERT ON follows
FOR EACH ROW
EXECUTE FUNCTION fn_notify_follow();


-- ============================================================================
-- INDEXING STRATEGIES
-- ============================================================================

-- ----------------------------------------------------------------------------
-- Foreign key indexes
-- ----------------------------------------------------------------------------
CREATE INDEX idx_post_user_id ON post(user_id);
CREATE INDEX idx_comments_post_id ON comments(post_id);
CREATE INDEX idx_comments_user_id ON comments(user_id);
CREATE INDEX idx_post_likes_post_id ON post_likes(post_id);
CREATE INDEX idx_post_likes_user_id ON post_likes(user_id);
CREATE INDEX idx_follows_follower_id ON follows(follower_id);
CREATE INDEX idx_follows_followee_id ON follows(followee_id);
CREATE INDEX idx_post_tags_hashtag_id ON post_tags(hashtag_id);
CREATE INDEX idx_notifications_user_id ON notifications(user_id);

-- ----------------------------------------------------------------------------
-- Composite/supporting indexes
-- ----------------------------------------------------------------------------
CREATE INDEX idx_bookmarks_user_id ON bookmarks(user_id);
CREATE INDEX idx_bookmarks_post_id ON bookmarks(post_id);
CREATE INDEX idx_post_tags_post_id ON post_tags(post_id);
CREATE INDEX idx_notifications_unread ON notifications(user_id, is_read) WHERE is_read = FALSE;

-- ----------------------------------------------------------------------------
-- Partial indexes
-- ----------------------------------------------------------------------------
-- PARTIAL INDEX: Active posts filtered by soft-delete flag, ordered by recency.
-- Directly accelerates user profile views and feed generation queries.
CREATE INDEX idx_post_active_user_created ON post (user_id, created_at DESC) WHERE deleted_at IS NULL;

-- ----------------------------------------------------------------------------
-- Vector indexes
-- ----------------------------------------------------------------------------
-- TASK 5 INDEX: Approximate Nearest Neighbor (ANN) HNSW index on embeddings.
-- Uses cosine distance metric (vector_cosine_ops).
CREATE INDEX idx_post_vectors_embedding_hnsw
    ON post_vectors USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);
