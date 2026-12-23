export class ModerationAPIError extends Error {
  public statusCode: number;
  public error: any;
  
  constructor(statusCode: number, error: any) {
    super(`API Error ${statusCode}: ${error.message || 'Unknown error'}`);
    this.statusCode = statusCode;
    this.error = error;
    this.name = 'ModerationAPIError';
  }
}


/**
 * Read the error from a response body. The API answers {detail: {code, message}},
 * request validation {detail: [...]}, the rate limiter {error: "..."}, and a proxy may send HTML.
 */
export function parseError(data: any): any {
  const error = data?.error ?? data?.detail ?? data;
  if (Array.isArray(error)) {
    return { message: error.map((item) => item?.msg ?? String(item)).join('; ') };
  }
  if (error && typeof error === 'object') {
    return error;
  }
  return { message: error ? String(error).slice(0, 200) : 'Unknown error' };
}
