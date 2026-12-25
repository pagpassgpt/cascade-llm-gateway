-- Atomic token bucket.
-- KEYS[1] bucket hash
-- ARGV[1] capacity_micro
-- ARGV[2] refill_per_sec_micro
-- ARGV[3] now_ms
-- ARGV[4] requested_micro
-- ARGV[5] ttl_ms
-- Returns {allowed, remaining_micro, retry_after_ms, capacity_micro}

local key = KEYS[1]
local capacity = tonumber(ARGV[1])
local refill_per_sec_micro = tonumber(ARGV[2])
local now_ms = tonumber(ARGV[3])
local requested = tonumber(ARGV[4])
local ttl_ms = tonumber(ARGV[5])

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

local allowed = 0
local retry_after = 0
if tokens >= requested then
  tokens = tokens - requested
  allowed = 1
else
  local deficit = requested - tokens
  if refill_per_sec_micro <= 0 then
    retry_after = 60000
  else
    retry_after = math.ceil(deficit * 1000 / refill_per_sec_micro)
  end
end

redis.call('HSET', key, 'tokens', tokens, 'ts', now_ms)
redis.call('PEXPIRE', key, ttl_ms)
return {allowed, tokens, retry_after, capacity}
