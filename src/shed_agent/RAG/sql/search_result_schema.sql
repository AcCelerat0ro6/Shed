-- Install the text-storage schema or upgrade an earlier Shed bootstrap in place.
-- Keep the search_path on the target schema for the entire transaction.
BEGIN;

CREATE EXTENSION IF NOT EXISTS "uuid-ossp";

CREATE TABLE IF NOT EXISTS knowledges (
    id varchar(36) PRIMARY KEY DEFAULT uuid_generate_v4(),
    knowledge_base_id varchar(36) NOT NULL,
    type varchar(50) NOT NULL,
    title varchar(255) NOT NULL,
    description text,
    source varchar(2048) NOT NULL,
    parse_status varchar(50) NOT NULL DEFAULT 'unprocessed',
    file_name varchar(255),
    metadata jsonb,
    deleted_at timestamptz
);

CREATE TABLE IF NOT EXISTS chunks (
    id varchar(36) PRIMARY KEY DEFAULT uuid_generate_v4(),
    knowledge_base_id varchar(36) NOT NULL,
    knowledge_id varchar(36) NOT NULL,
    content text NOT NULL,
    chunk_index integer NOT NULL,
    start_at integer NOT NULL,
    end_at integer NOT NULL,
    chunk_type varchar(20) NOT NULL DEFAULT 'text',
    is_enabled boolean NOT NULL DEFAULT true,
    parent_chunk_id varchar(36),
    pre_chunk_id varchar(36),
    next_chunk_id varchar(36),
    deleted_at timestamptz
);

ALTER TABLE knowledges
    ADD COLUMN IF NOT EXISTS channel varchar(50) NOT NULL DEFAULT 'web',
    ADD COLUMN IF NOT EXISTS enable_status varchar(50) NOT NULL DEFAULT 'enabled',
    ADD COLUMN IF NOT EXISTS embedding_model_id varchar(64),
    ADD COLUMN IF NOT EXISTS file_type varchar(50),
    ADD COLUMN IF NOT EXISTS file_size bigint,
    ADD COLUMN IF NOT EXISTS file_path text,
    ADD COLUMN IF NOT EXISTS file_hash varchar(64),
    ADD COLUMN IF NOT EXISTS storage_size bigint NOT NULL DEFAULT 0,
    ADD COLUMN IF NOT EXISTS custom_metadata jsonb NOT NULL DEFAULT '{}'::jsonb,
    ADD COLUMN IF NOT EXISTS created_at timestamptz DEFAULT CURRENT_TIMESTAMP,
    ADD COLUMN IF NOT EXISTS updated_at timestamptz DEFAULT CURRENT_TIMESTAMP,
    ADD COLUMN IF NOT EXISTS processed_at timestamptz,
    ADD COLUMN IF NOT EXISTS error_message text;

ALTER TABLE chunks
    ADD COLUMN IF NOT EXISTS image_info text,
    ADD COLUMN IF NOT EXISTS relation_chunks jsonb,
    ADD COLUMN IF NOT EXISTS indirect_relation_chunks jsonb,
    ADD COLUMN IF NOT EXISTS metadata jsonb,
    ADD COLUMN IF NOT EXISTS status integer NOT NULL DEFAULT 0,
    ADD COLUMN IF NOT EXISTS content_hash varchar(64),
    ADD COLUMN IF NOT EXISTS content_revision integer NOT NULL DEFAULT 0,
    ADD COLUMN IF NOT EXISTS index_status varchar(16) NOT NULL DEFAULT 'ready',
    ADD COLUMN IF NOT EXISTS last_editor_id varchar(64) NOT NULL DEFAULT '',
    ADD COLUMN IF NOT EXISTS context_header text NOT NULL DEFAULT '',
    ADD COLUMN IF NOT EXISTS source_locators jsonb,
    ADD COLUMN IF NOT EXISTS created_at timestamptz DEFAULT CURRENT_TIMESTAMP,
    ADD COLUMN IF NOT EXISTS updated_at timestamptz DEFAULT CURRENT_TIMESTAMP;

DO $upgrade$
BEGIN
    -- Older Shed databases did not store a knowledge type. Use the empty
    -- string for those rows only. Future inserts must supply the type.
    IF NOT EXISTS (SELECT 1 FROM pg_attribute
                   WHERE attrelid = 'knowledges'::regclass AND attname = 'type' AND NOT attisdropped) THEN
        ALTER TABLE knowledges ADD COLUMN type varchar(50) NOT NULL DEFAULT '';
        ALTER TABLE knowledges ALTER COLUMN type DROP DEFAULT;
    END IF;

    -- Like migration 000078, seed the original content when the column is
    -- introduced. A later edit may have an intentionally empty original.
    IF NOT EXISTS (SELECT 1 FROM pg_attribute
                   WHERE attrelid = 'chunks'::regclass AND attname = 'source_content' AND NOT attisdropped) THEN
        ALTER TABLE chunks ADD COLUMN source_content text NOT NULL DEFAULT '';
        UPDATE chunks SET source_content = content WHERE content IS NOT NULL AND content <> '';
    END IF;
END
$upgrade$;

CREATE INDEX IF NOT EXISTS idx_knowledges_base_id ON knowledges (knowledge_base_id);
CREATE INDEX IF NOT EXISTS idx_knowledges_parse_status ON knowledges (parse_status);
CREATE INDEX IF NOT EXISTS idx_knowledges_enable_status ON knowledges (enable_status);
CREATE INDEX IF NOT EXISTS idx_chunks_base_id ON chunks (knowledge_base_id);
CREATE INDEX IF NOT EXISTS idx_chunks_knowledge_id ON chunks (knowledge_id);
CREATE INDEX IF NOT EXISTS idx_chunks_knowledge_enabled ON chunks (knowledge_id, is_enabled, deleted_at);
CREATE INDEX IF NOT EXISTS idx_chunks_parent_id ON chunks (parent_chunk_id);
CREATE INDEX IF NOT EXISTS idx_chunks_chunk_type ON chunks (chunk_type);
CREATE INDEX IF NOT EXISTS idx_chunks_content_hash ON chunks (content_hash);

COMMIT;
