-- Credit tokens back into a bucket without exceeding capacity.
-- Pending refill is applied before the credit so a refund cannot erase idle tokens.
-- KEYS[1] bucket hash
-- ARGV[1] capacity_micro
-- ARGV[2] refund_micro
-- ARGV[3] now_ms
-- ARGV[4] ttl_ms
-- ARGV[5] refill_per_sec_micro
-- Returns {tokens_micro}

local key = KEYS[1]
local capacity = tonumber(ARGV[1])
local refund = tonumber(ARGV[2])
local now_ms = tonumber(ARGV[3])
local ttl_ms = tonumber(ARGV[4])
local refill_per_sec_micro = tonumber(ARGV[5])

local data = redis.call('HMGET', key, 'tokens', 'ts')
local tokens = tonumber(data[1])
local ts = tonumber(data[2])

if tokens == nil or ts == nil then
  tokens = capacity
  ts = now_ms
end

local elapsed = now_ms - ts
if elapsed < 0 then
  elapsed = 0
end

local added = math.floor(elapsed * refill_per_sec_micro / 1000)
tokens = tokens + added
if tokens > capacity then
  tokens = capacity
end

tokens = tokens + refund
if tokens > capacity then
  tokens = capacity
end
if tokens < 0 then
  tokens = 0
end

redis.call('HSET', key, 'tokens', tokens, 'ts', now_ms)
redis.call('PEXPIRE', key, ttl_ms)
return {tokens}
