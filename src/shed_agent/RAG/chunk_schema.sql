-- Apply after sql/search_result_schema.sql, with the same search_path.
BEGIN;

ALTER TABLE knowledges
    ADD COLUMN IF NOT EXISTS summary_status varchar(50) NOT NULL DEFAULT 'none',
    ADD COLUMN IF NOT EXISTS pending_subtasks_count integer NOT NULL DEFAULT 0,
    ADD COLUMN IF NOT EXISTS profile jsonb,
    ADD COLUMN IF NOT EXISTS parse_attempt integer NOT NULL DEFAULT 0,
    ADD COLUMN IF NOT EXISTS document_dispatched_attempt integer NOT NULL DEFAULT 0;

CREATE INDEX IF NOT EXISTS idx_knowledges_import_hash
    ON knowledges (knowledge_base_id, file_hash) WHERE deleted_at IS NULL;

-- 记录所有解析图片（包含超出多模态预算的图片），不依赖下游是否生成子块。
CREATE TABLE IF NOT EXISTS rag_document_images (
    knowledge_id varchar(36) REFERENCES knowledges(id) ON DELETE CASCADE,
    image_index integer NOT NULL,
    serving_url text NOT NULL,
    mime_type text NOT NULL,
    source_locators jsonb NOT NULL,
    PRIMARY KEY (knowledge_id, image_index)
);

CREATE TABLE IF NOT EXISTS rag_knowledge_bases (
    id varchar(36) PRIMARY KEY,
    config jsonb NOT NULL,
    generated_profile jsonb
);

-- 与文献和分块一样，软删除的知识库不参与按 ID 回查。旧目录中的记录均保持可见。
ALTER TABLE rag_knowledge_bases
    ADD COLUMN IF NOT EXISTS deleted_at timestamptz;

-- One outstanding slot per summary / question batch. Redelivery cannot drain another batch.
CREATE TABLE IF NOT EXISTS rag_post_process_slots (
    knowledge_id varchar(36) REFERENCES knowledges(id) ON DELETE CASCADE,
    attempt integer NOT NULL,
    slot text NOT NULL,
    PRIMARY KEY (knowledge_id, attempt, slot)
);

ALTER TABLE chunks
    ADD COLUMN IF NOT EXISTS flags integer NOT NULL DEFAULT 1;

CREATE INDEX IF NOT EXISTS idx_chunks_replacement
    ON chunks (knowledge_id, chunk_index, chunk_type, created_at)
    WHERE deleted_at IS NULL;

-- Shared outbox for document, multimodal, postprocess, summary and question workers.
CREATE TABLE IF NOT EXISTS rag_tasks (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    queue text NOT NULL,
    task_type text NOT NULL,
    payload jsonb NOT NULL,
    max_retry integer NOT NULL,
    timeout_seconds integer NOT NULL,
    created_at timestamptz NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS idx_rag_tasks_queue ON rag_tasks (queue, id);

ALTER TABLE rag_tasks
    ADD COLUMN IF NOT EXISTS retry_count integer NOT NULL DEFAULT 0,
    ADD COLUMN IF NOT EXISTS available_at timestamptz NOT NULL DEFAULT CURRENT_TIMESTAMP,
    ADD COLUMN IF NOT EXISTS lease_id uuid,
    ADD COLUMN IF NOT EXISTS dedup_key text,
    ADD COLUMN IF NOT EXISTS failure text;

CREATE UNIQUE INDEX IF NOT EXISTS idx_rag_tasks_dedup ON rag_tasks (dedup_key);

CREATE INDEX IF NOT EXISTS idx_rag_tasks_ready ON rag_tasks (queue, task_type, available_at, id)
    WHERE failure IS NULL;

CREATE INDEX IF NOT EXISTS idx_rag_document_deliveries ON rag_tasks ((payload->>'knowledge_id'), id)
    WHERE task_type='document:process' AND failure IS NULL;

-- All producers, including transactional fan-out, wake listeners only on commit.
-- Do not wake on future deliveries. Polling picks them up when due.
CREATE OR REPLACE FUNCTION shed_notify_rag_task() RETURNS trigger
LANGUAGE plpgsql AS $notify$
BEGIN
    IF NEW.available_at <= CURRENT_TIMESTAMP THEN
        PERFORM pg_notify('shed_rag_tasks', NEW.queue);
    END IF;
    RETURN NEW;
END;
$notify$;

DROP TRIGGER IF EXISTS shed_rag_task_ready ON rag_tasks;
CREATE TRIGGER shed_rag_task_ready
    AFTER INSERT OR UPDATE OF available_at, lease_id ON rag_tasks
    FOR EACH ROW WHEN (NEW.failure IS NULL AND NEW.lease_id IS NULL
        AND NEW.queue IN ('default', 'multimodal', 'postprocess', 'summary', 'question'))
    EXECUTE FUNCTION shed_notify_rag_task();

CREATE TABLE IF NOT EXISTS rag_multimodal_pending (
    knowledge_id varchar(36) PRIMARY KEY,
    counter_batch text NOT NULL,
    pending integer NOT NULL,
    expires_at timestamptz NOT NULL
);

ALTER TABLE rag_multimodal_pending
    ADD COLUMN IF NOT EXISTS completed_images bigint[] NOT NULL DEFAULT '{}';

-- Upgrade previously installed producers while retaining their pending counters.
DO $upgrade$
BEGIN
    IF EXISTS (
        SELECT 1 FROM pg_attribute WHERE attrelid='rag_multimodal_pending'::regclass
            AND attname='counter_batch' AND atttypid='uuid'::regtype AND NOT attisdropped
    ) THEN
        ALTER TABLE rag_multimodal_pending ALTER COLUMN counter_batch TYPE text USING counter_batch::text;
    END IF;
END
$upgrade$;

COMMIT;
