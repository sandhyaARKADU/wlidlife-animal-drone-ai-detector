-- Create test user in the database
-- This user is used for unauthenticated requests during development/testing

INSERT INTO users (
    id,
    email,
    password_hash,
    name,
    role,
    is_active,
    created_at,
    updated_at
) VALUES (
    'test-user-id',
    'test@test.com',
    '',
    'Test User',
    'viewer',
    1,
    NOW(),
    NOW()
) ON DUPLICATE KEY UPDATE
    name = VALUES(name),
    role = VALUES(role),
    is_active = VALUES(is_active),
    updated_at = VALUES(updated_at);

-- Verify user was created
SELECT '✅ Test user created successfully' as message, id, email, name 
FROM users 
WHERE id = 'test-user-id';
