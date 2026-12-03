CREATE TABLE IF NOT EXISTS public.rgb_iris_profiles (
    participant text PRIMARY KEY,
    full_name text NOT NULL CHECK (length(trim(full_name)) BETWEEN 1 AND 100)
);

CREATE TABLE IF NOT EXISTS public.rgb_iris_references (
    participant text NOT NULL,
    eye_side text NOT NULL CHECK (eye_side IN ('left', 'right')),
    sample_id text NOT NULL,
    encoder_format text NOT NULL,
    checkpoint_sha256 text NOT NULL,
    embedding bytea NOT NULL CHECK (octet_length(embedding) = 393216),
    PRIMARY KEY (participant, eye_side, sample_id, encoder_format, checkpoint_sha256)
);

-- Web enrollment is opt-in so older experimental references are excluded.
ALTER TABLE public.rgb_iris_references
    ADD COLUMN IF NOT EXISTS web_enabled boolean NOT NULL DEFAULT false;

ALTER TABLE public.rgb_iris_profiles
    ADD COLUMN IF NOT EXISTS password_salt bytea,
    ADD COLUMN IF NOT EXISTS password_hash bytea;
