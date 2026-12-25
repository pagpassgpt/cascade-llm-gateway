-- Atomically reserve microdollars against a hard budget.
-- KEYS[1] budget hash
-- ARGV[1] amount_micro
-- ARGV[2] hard_limit_micro
-- Returns {allowed, spent, reserved, hard_limit}

local key = KEYS[1]
local amount = tonumber(ARGV[1])
local limit = tonumber(ARGV[2])

local spent = tonumber(redis.call('HGET', key, 'spent') or '0')
local reserved = tonumber(redis.call('HGET', key, 'reserved') or '0')

if spent + reserved + amount > limit then
  return {0, spent, reserved, limit}
end

reserved = reserved + amount
redis.call('HSET', key, 'reserved', reserved, 'limit', limit)
return {1, spent, reserved, limit}
